
#!/bin/bash

WANDB_DISABLED=true
WANDB_MODE=disabled
DATASET="esci_us"
OUTPUT_DIR="$DATASET/xxx/"
PER_DEVICE_BATCH_SIZE=512
LEARNING_RATE="5e-4"
EPOCHS=100
INDEX_FILE=".index.xxx.json"
TEMPERATURE=1.0
DATA_PATH="MERGE-main/data"
BASE_MODEL="xxx"
MASTER_PORT=2317
NPROC_PER_NODE=1
LATENT_TOKEN_LENGTH=3
CATEGORY_PATH="MERGE-main/data/product_id_to_category.json"
AUX_LOSS_WEIGHT=0.1
ALPHA=0.1
BETA=0.05


while [[ $# -gt 0 ]]; do
    case $1 in
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --per_device_batch_size)
            PER_DEVICE_BATCH_SIZE="$2"
            shift 2
            ;;
        --learning_rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --index_file)
            INDEX_FILE="$2"
            shift 2
            ;;
        --temperature)
            TEMPERATURE="$2"
            shift 2
            ;;
        --data_path)
            DATA_PATH="$2"
            shift 2
            ;;
        --base_model)
            BASE_MODEL="$2"
            shift 2
            ;;
        --master_port)
            MASTER_PORT="$2"
            shift 2
            ;;
        --nproc_per_node)
            NPROC_PER_NODE="$2"
            shift 2
            ;;
        --wandb_disabled)
            WANDB_DISABLED="$2"
            shift 2
            ;;
        --wandb_mode)
            WANDB_MODE="$2"
            shift 2
            ;;
        --latent_token_length)
            LATENT_TOKEN_LENGTH="$2"
            shift 2
            ;;
        --category_path)
            CATEGORY_PATH="$2"
            shift 2
            ;;
        --aux_loss_weight)
            AUX_LOSS_WEIGHT="$2"
            shift 2
            ;;
        --alpha)
            ALPHA="$2"
            shift 2
            ;;
        --beta)
            BETA="$2"
            shift 2
            ;;
        --pretrained)
            PRETRAINED=true
            shift
            ;;
        --help)
            echo "Usage: $0 [parameters]"
            echo ""
            echo "Parameters:"
            echo "  --dataset <value>               dataset name (default: esci_us)"
            echo "  --output_dir <value>          output directory (default: \$DATASET/xxx/)"
            echo "  --per_device_batch_size <value>  per device batch size (default: 512)"
            echo "  --learning_rate <value>         learning rate (default: 5e-4)"
            echo "  --epochs <value>               training epochs (default: 100)"
            echo "  --index_file <value>        index file (default: .index.xxx.json)"
            echo "  --temperature <value>           temperature parameter (default: 1.0)"
            echo "  --data_path <value>           data path (default: MERGE-main/data)"
            echo "  --base_model <value>          base model path (default: xxx)"
            echo "  --master_port <value>       master port (default: 2317)"
            echo "  --nproc_per_node <value>     number of processes per node (default: 1)"
            echo "  --wandb_disabled <true/false>  disable wandb (default: true)"
            echo "  --wandb_mode <value>         wandb mode (default: disabled)"
            echo "  --latent_token_length <value>   latent token length (default: 3)"
            echo "  --category_path <value>       category mapping JSON file path"
            echo "  --aux_loss_weight <value>       auxiliary loss weight (default: 0.1)"
            echo "  --alpha <value>               weight for category loss (default: 0.1)"
            echo "  --beta <value>                weight for contrastive loss (default: 0.05)"
            echo "  --pretrained                 use pretrained mode"
            echo "  --help                       show help information"
            exit 0
            ;;
        *)
            echo "Error: unknown parameter '$1'"
            echo "Use --help to see help information"
            exit 1
            ;;
    esac
done

DATASET=${DATASET:-"xxx"}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-512}
LEARNING_RATE=${LEARNING_RATE:-"5e-4"}
EPOCHS=${EPOCHS:-100}
INDEX_FILE=${INDEX_FILE:-".index.xxx.json"}
TEMPERATURE=${TEMPERATURE:-1.0}
DATA_PATH=${DATA_PATH:-"MERGE-main/data"}
BASE_MODEL=${BASE_MODEL:-"xxx"}
MASTER_PORT=${MASTER_PORT:-2317}
NPROC_PER_NODE=${NPROC_PER_NODE:-1}
WANDB_DISABLED=${WANDB_DISABLED:-true}
WANDB_MODE=${WANDB_MODE:-disabled}
PRETRAINED=${PRETRAINED:-false}
LATENT_TOKEN_LENGTH=${LATENT_TOKEN_LENGTH:-3}
CATEGORY_PATH=${CATEGORY_PATH:-"MERGE-main/data/product_id_to_category.json"}
AUX_LOSS_WEIGHT=${AUX_LOSS_WEIGHT:-0.1}
ALPHA=${ALPHA:-0.1}
BETA=${BETA:-0.05}


OUTPUT_DIR=${OUTPUT_DIR:-"$DATASET/xxx/"}

export WANDB_DISABLED=$WANDB_DISABLED
export WANDB_MODE=$WANDB_MODE

TRAIN_CMD="torchrun --nproc_per_node=$NPROC_PER_NODE --master_port=$MASTER_PORT finetune.py \
    --output_dir \"$OUTPUT_DIR\" \
    --dataset \"$DATASET\" \
    --per_device_batch_size \"$PER_DEVICE_BATCH_SIZE\" \
    --learning_rate \"$LEARNING_RATE\" \
    --epochs \"$EPOCHS\" \
    --index_file \"$INDEX_FILE\" \
    --temperature \"$TEMPERATURE\" \
    --data_path \"$DATA_PATH\" \
    --base_model \"$BASE_MODEL\" \
    --latent_token_length \"$LATENT_TOKEN_LENGTH\" \
    --category_path \"$CATEGORY_PATH\" \
    --aux_loss_weight \"$AUX_LOSS_WEIGHT\" \
    --alpha \"$ALPHA\" \
    --beta \"$BETA\""

if [ "$PRETRAINED" = true ]; then
    TRAIN_CMD="$TRAIN_CMD --pretrained"
fi

echo "Training parameters:"
echo "  DATASET: $DATASET"
echo "  OUTPUT_DIR: $OUTPUT_DIR"
echo "  PER_DEVICE_BATCH_SIZE: $PER_DEVICE_BATCH_SIZE"
echo "  LEARNING_RATE: $LEARNING_RATE"
echo "  EPOCHS: $EPOCHS"
echo "  INDEX_FILE: $INDEX_FILE"
echo "  TEMPERATURE: $TEMPERATURE"
echo "  DATA_PATH: $DATA_PATH"
echo "  BASE_MODEL: $BASE_MODEL"
echo "  MASTER_PORT: $MASTER_PORT"
echo "  NPROC_PER_NODE: $NPROC_PER_NODE"
echo "  WANDB_DISABLED: $WANDB_DISABLED"
echo "  WANDB_MODE: $WANDB_MODE"
echo "  LATENT_TOKEN_LENGTH: $LATENT_TOKEN_LENGTH"
echo "  CATEGORY_PATH: $CATEGORY_PATH"
echo "  AUX_LOSS_WEIGHT: $AUX_LOSS_WEIGHT"
echo "  ALPHA: $ALPHA"
echo "  BETA: $BETA"
echo "  PRETRAINED: $PRETRAINED"
echo ""

eval $TRAIN_CMD