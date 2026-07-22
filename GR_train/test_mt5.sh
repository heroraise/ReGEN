export WANDB_DISABLED=true
#!/bin/bash
USER_HOME=""
PROJECT_ROOT="${USER_HOME}/latent-reasoning-gr"
DATASET="esci_es"
CKPT_STEP="checkpoint-xxx" 
MODEL_NAME="esci_es_from_pretrained_t5_base_latent_reasoning_v8_0129_ce_con_step3"
DATA_PATH="${PROJECT_ROOT}/MERGE-main/data/"
OUTPUT_DIR="${PROJECT_ROOT}/results/${MODEL_NAME}/${DATASET}/"
RESULTS_FILE="${OUTPUT_DIR}res.json"

CKPT_PATH="${PROJECT_ROOT}/gr_checkpoint/${DATASET}/${MODEL_NAME}"

mkdir -p "$OUTPUT_DIR"

echo "Running experiment on: $DATASET"
echo "Checkpoint: $CKPT_PATH"
python3 test_mt5.py \
    --gpu_id 0 \
    --ckpt_path $CKPT_PATH \
    --dataset $DATASET \
    --data_path $DATA_PATH \
    --results_file $RESULTS_FILE \
    --test_batch_size 1 \
    --num_beams 100 \
    --test_prompt_ids 0 \
    --category_path "MERGE-main/data/esci_es/product_categories.json" \
    --latent_token_length 3\
    --index_file .index.epoch10000.32cb1000epochs.json

