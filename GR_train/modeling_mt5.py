import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F
from transformers.models.mt5.modeling_mt5 import MT5ForConditionalGeneration
from transformers.models.mt5.configuration_mt5 import MT5Config
from transformers.modeling_outputs import Seq2SeqLMOutput

def multi_positive_contrastive_loss(query_emb, group_emb, group_mask=None, temperature=0.07):
    B, D = query_emb.shape
    _, G, _ = group_emb.shape

    query_norm = F.normalize(query_emb, dim=-1)
    group_norm = F.normalize(group_emb, dim=-1)

    group_flat = group_norm.view(-1, D)

    logits = torch.matmul(query_norm, group_flat.T) / temperature

    block_mask = torch.eye(B, device=query_emb.device).repeat_interleave(G, dim=1).bool()
    
    if group_mask is not None:
        flat_valid_mask = group_mask.view(-1).unsqueeze(0)
        final_pos_mask = block_mask & flat_valid_mask
    else:
        final_pos_mask = block_mask

    log_probs = F.log_softmax(logits, dim=1)
    
    pos_log_probs = log_probs.masked_select(final_pos_mask)
    
    if pos_log_probs.numel() == 0:
        return torch.tensor(0.0, device=query_emb.device, requires_grad=True)

    loss = -pos_log_probs.mean()
    return loss


class CategoryClassifier(nn.Module):
    def __init__(self, hidden_size, num_classes, dropout=0.1):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(), 
            nn.Dropout(dropout)
        )
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        embedding = self.projector(x)
        logits = self.classifier(embedding)
        return logits, embedding


class ReGEN(MT5ForConditionalGeneration):
    def __init__(self, config: MT5Config, latent_token_length=3,  num_categories_list=[10, 50, 100], alpha=0.1, beta=0.05):
        super().__init__(config)
        
        self.num_latent_steps = latent_token_length
        num_categories_list = num_categories_list[:latent_token_length]
        
        self.category_heads = nn.ModuleList([
            CategoryClassifier(config.d_model, num_c) for num_c in num_categories_list
        ])
        
        self.alpha = alpha
        self.beta = beta
        
        print(f"Latent Categories Config: {num_categories_list}")
        self.category_heads.apply(self._init_weights)
        self.loss_fct = CrossEntropyLoss(ignore_index=-100)
        
        self._last_loss_lm = None
        self._last_loss_category = None
        self._last_loss_contrastive = None

        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        decoder_input_ids=None,
        past_key_values=None,
        encoder_outputs=None,
        labels=None,
        use_cache=None,
        return_dict=None,
        category_labels=None,
        group_category_labels=None,
        **kwargs
    ):
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        
        if encoder_outputs is None:
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                **kwargs
            )
        is_inference_start = (past_key_values is None) or (isinstance(past_key_values, tuple) and len(past_key_values) == 0)
        
        if not is_inference_start and hasattr(past_key_values, "get_seq_length"):
             if past_key_values.get_seq_length() == 0:
                 is_inference_start = True

        if labels is not None:
            return self._forward_training(
                input_ids, attention_mask, decoder_input_ids, 
                labels, category_labels, group_category_labels,
                encoder_outputs, return_dict, **kwargs
            )

        elif is_inference_start:
            return self._forward_inference_start(
                decoder_input_ids, encoder_outputs, attention_mask, return_dict
            )

        else:
            return self._forward_inference_step(
                decoder_input_ids, past_key_values, encoder_outputs, attention_mask, return_dict
            )

    def _get_top_k_indices(self, logits, k=100):
        top_k_values, top_k_indices = torch.topk(logits, k=min(k, logits.size(-1)), dim=-1)
        return top_k_indices
    
    def _forward_training(self, input_ids, attention_mask, decoder_input_ids, labels, category_labels, group_category_labels, encoder_outputs, return_dict, **kwargs):
        if decoder_input_ids is None and labels is not None:
            decoder_input_ids = self._shift_right(labels)

        decoder_inputs_embeds = self.shared(decoder_input_ids)
        current_input_embeds = decoder_inputs_embeds[:, 0:1, :]
        past_key_values = None
        
        total_category_loss = torch.tensor(0.0, device=decoder_input_ids.device)
        total_contrastive_loss = torch.tensor(0.0, device=decoder_input_ids.device)

        for i in range(self.num_latent_steps):
            outputs = self.decoder(
                inputs_embeds=current_input_embeds,
                past_key_values=past_key_values,
                encoder_hidden_states=encoder_outputs.last_hidden_state,
                encoder_attention_mask=attention_mask,
                use_cache=True,
                return_dict=True
            )
            
            last_hidden_state = outputs.last_hidden_state
            past_key_values = outputs.past_key_values
            
            current_latent_state = last_hidden_state.squeeze(1)

            if category_labels is not None:
                step_logits, step_query_emb = self.category_heads[i](current_latent_state)
                
                step_target = category_labels[:, i] 
                step_ce_loss = self.loss_fct(step_logits, step_target)
                total_category_loss += step_ce_loss
                
                if group_category_labels is not None:
                    step_group_ids = group_category_labels[:, i, :]
                    
                    valid_mask = step_group_ids != -100
                    
                    safe_group_ids = step_group_ids.clone()
                    safe_group_ids[~valid_mask] = 0
                    
                    class_weights = self.category_heads[i].classifier.weight
                    
                    step_group_embs = F.embedding(safe_group_ids, class_weights)
                    
                    step_contra_loss = multi_positive_contrastive_loss(
                        query_emb=step_query_emb,
                        group_emb=step_group_embs,
                        group_mask=valid_mask,
                        temperature=0.1
                    )
                    total_contrastive_loss += step_contra_loss

            current_input_embeds = last_hidden_state

        
        latent_output = current_input_embeds
        if self.config.tie_word_embeddings:
            latent_output = latent_output * (self.model_dim**-0.5)
        logits_first_token = self.lm_head(latent_output)

        text_inputs_embeds = decoder_inputs_embeds[:, 1:, :]
        lm_logits_rest = None
        
        if text_inputs_embeds.shape[1] > 0:
            outputs = self.decoder(
                inputs_embeds=text_inputs_embeds,
                past_key_values=past_key_values, 
                encoder_hidden_states=encoder_outputs.last_hidden_state,
                encoder_attention_mask=attention_mask,
                use_cache=False,
                return_dict=True
            )
            sequence_output = outputs.last_hidden_state
            if self.config.tie_word_embeddings:
                sequence_output = sequence_output * (self.model_dim**-0.5)
            lm_logits_rest = self.lm_head(sequence_output)

        if lm_logits_rest is not None:
            lm_logits = torch.cat([logits_first_token, lm_logits_rest], dim=1)
        else:
            lm_logits = logits_first_token

        lm_loss = self.loss_fct(lm_logits.view(-1, lm_logits.size(-1)), labels.view(-1))

        final_loss = lm_loss
        if category_labels is not None:
            final_loss += self.alpha * total_category_loss
        if group_category_labels is not None:
            final_loss += self.beta * total_contrastive_loss

        if not return_dict:
            return (final_loss, lm_logits)
        
        output = Seq2SeqLMOutput(
            loss=final_loss,
            logits=lm_logits,
            past_key_values=None, 
            encoder_last_hidden_state=encoder_outputs.last_hidden_state
        )
        
        output.loss_lm = lm_loss
        output.loss_category = self.alpha * total_category_loss
        output.loss_contrastive = self.beta * total_contrastive_loss

        self._last_loss_lm = lm_loss
        self._last_loss_category = self.alpha * total_category_loss
        self._last_loss_contrastive = self.beta * total_contrastive_loss

        return output

    def _forward_inference_start(self, decoder_input_ids, encoder_outputs, attention_mask, return_dict):
        current_input_embeds = self.shared(decoder_input_ids)
        past_key_values = None
        for _ in range(self.num_latent_steps):
            outputs = self.decoder(
                inputs_embeds=current_input_embeds,
                past_key_values=past_key_values,
                encoder_hidden_states=encoder_outputs.last_hidden_state,
                encoder_attention_mask=attention_mask,
                use_cache=True,
                return_dict=True
            )
            current_input_embeds = outputs.last_hidden_state
            past_key_values = outputs.past_key_values

        sequence_output = current_input_embeds
        if self.config.tie_word_embeddings:
            sequence_output = sequence_output * (self.model_dim**-0.5)
            
        lm_logits = self.lm_head(sequence_output)
        if not return_dict:
            return (lm_logits, past_key_values)
            
        return Seq2SeqLMOutput(
            logits=lm_logits,
            past_key_values=past_key_values,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state
        )

    def _forward_inference_step(self, decoder_input_ids, past_key_values, encoder_outputs, attention_mask, return_dict):
        outputs = self.decoder(
            input_ids=decoder_input_ids,
            past_key_values=past_key_values,
            encoder_hidden_states=encoder_outputs.last_hidden_state,
            encoder_attention_mask=attention_mask,
            use_cache=True,
            return_dict=True
        )
        sequence_output = outputs.last_hidden_state
        if self.config.tie_word_embeddings:
            sequence_output = sequence_output * (self.model_dim**-0.5)
        lm_logits = self.lm_head(sequence_output)

        if not return_dict:
            return (lm_logits, outputs.past_key_values)

        return Seq2SeqLMOutput(
            logits=lm_logits,
            past_key_values=outputs.past_key_values,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state
        )
    def predict_latent_categories(self, input_ids, attention_mask=None, top_k=100):
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        decoder_input_ids = torch.full(
            (input_ids.shape[0], 1),
            self.config.decoder_start_token_id,
            device=input_ids.device,
            dtype=torch.long
        )
        
        current_input_embeds = self.shared(decoder_input_ids)
        past_key_values = None
        
        all_topk_ids = []

        for i in range(self.num_latent_steps):
            outputs = self.decoder(
                inputs_embeds=current_input_embeds,
                past_key_values=past_key_values,
                encoder_hidden_states=encoder_outputs.last_hidden_state,
                encoder_attention_mask=attention_mask,
                use_cache=True,
                return_dict=True
            )
            
            last_hidden_state = outputs.last_hidden_state
            past_key_values = outputs.past_key_values
            current_input_embeds = last_hidden_state 
            
            current_state = last_hidden_state.squeeze(1)
            logits, _ = self.category_heads[i](current_state)
            
            _, topk_indices = torch.topk(logits, k=top_k, dim=-1)
            all_topk_ids.append(topk_indices)
            
        return torch.stack(all_topk_ids, dim=1)