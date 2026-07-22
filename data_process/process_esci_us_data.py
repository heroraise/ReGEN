"""
Process ESCI US small version data to generate required JSON files.

This script reads the parquet file and generates:
1. esci_us.item.json - Product information indexed by product index
2. product_id_to_index.json - Mapping from product_id to index
3. esci_us.train.json - Training data (query -> [(product_id, label)])
4. esci_us.test.json - Test data (query -> [(product_id, label)])
5. esci_us.test.seen.json - Test data with only products seen in training set
"""

import pandas as pd
import json
import os
from pathlib import Path


def process_esci_us_data(input_parquet_path, output_dir, lang='us', use_small_version_only=True):
    """
    Process ESCI US data and generate required JSON files.

    Args:
        input_parquet_path (str): Path to the input parquet file
        output_dir (str): Directory to save output JSON files
        lang (str): Language code (default: 'us')
        use_small_version_only (bool): Whether to filter only small_version=True entries (default: True)
    """

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading data from {input_parquet_path}...")
    df = pd.read_parquet(input_parquet_path)
    print(f"Loaded {len(df)} records")

    # Filter to only small version if requested
    if use_small_version_only:
        df = df[df['small_version'] == True]
        print(f"Filtered to small_version=True: {len(df)} records")

    # ===== Step 1: Generate item.json and product_id_to_index.json =====
    print("\n" + "="*80)
    print("Step 1: Generating item.json and product_id_to_index.json")
    print("="*80)

    # Select relevant columns for product information
    selected_columns = df[['product_id', 'product_title', 'product_description',
                           'product_bullet_point', 'product_brand', 'product_color']].drop_duplicates()

    print(f"Found {len(selected_columns)} unique products")

    # Create product info dictionary indexed by product_id
    product_info_dict = selected_columns.set_index('product_id').T.to_dict()

    # Create indexed product info dictionary and product_id_to_index mapping
    indexed_product_info_dict = {}
    product_id_to_index = {}

    for index, (product_id, product_info) in enumerate(product_info_dict.items()):
        indexed_product_info_dict[index] = product_info
        product_id_to_index[product_id] = index

    print(f"Created {len(indexed_product_info_dict)} indexed products")
    print(f"Created {len(product_id_to_index)} product_id_to_index mappings")

    # Save item.json
    item_json_path = os.path.join(output_dir, f'esci_{lang}.item.json')
    with open(item_json_path, 'w', encoding='utf-8') as f:
        json.dump(indexed_product_info_dict, f, ensure_ascii=False, indent=4)
    print(f"Saved item.json to {item_json_path}")

    # Save product_id_to_index.json
    product_id_to_index_path = os.path.join(output_dir, 'product_id_to_index.json')
    with open(product_id_to_index_path, 'w', encoding='utf-8') as f:
        json.dump(product_id_to_index, f, ensure_ascii=False, indent=4)
    print(f"Saved product_id_to_index.json to {product_id_to_index_path}")

    # ===== Step 2: Generate train.json and test.json =====
    print("\n" + "="*80)
    print("Step 2: Generating train.json and test.json")
    print("="*80)

    # Extract train and test data
    train_query_docs = df[df['split'] == 'train'][['query', 'product_id', 'esci_label']].drop_duplicates()
    test_query_docs = df[df['split'] == 'test'][['query', 'product_id', 'esci_label']].drop_duplicates()

    print(f"Train set: {len(train_query_docs)} query-product pairs")
    print(f"Test set: {len(test_query_docs)} query-product pairs")

    # Convert to dictionary format: query -> [(product_id, label), ...]
    train_data_dict = train_query_docs.groupby('query').apply(
        lambda x: list(zip(x['product_id'], x['esci_label']))
    ).to_dict()

    test_data_dict = test_query_docs.groupby('query').apply(
        lambda x: list(zip(x['product_id'], x['esci_label']))
    ).to_dict()

    print(f"Train data: {len(train_data_dict)} unique queries")
    print(f"Test data: {len(test_data_dict)} unique queries")

    # Save train.json
    train_json_path = os.path.join(output_dir, f'esci_{lang}.train.json')
    with open(train_json_path, 'w', encoding='utf-8') as f:
        json.dump(train_data_dict, f, ensure_ascii=False, indent=4)
    print(f"Saved train.json to {train_json_path}")

    # Save test.json
    test_json_path = os.path.join(output_dir, f'esci_{lang}.test.json')
    with open(test_json_path, 'w', encoding='utf-8') as f:
        json.dump(test_data_dict, f, ensure_ascii=False, indent=4)
    print(f"Saved test.json to {test_json_path}")

    # ===== Step 3: Generate test.seen.json (test data with only seen products) =====
    print("\n" + "="*80)
    print("Step 3: Generating test.seen.json (only products seen in training)")
    print("="*80)

    # Get all product_ids that appear in training set
    train_product_ids = set()
    for products_list in train_data_dict.values():
        for product_id, _ in products_list:
            train_product_ids.add(product_id)

    print(f"Found {len(train_product_ids)} unique product_ids in training set")

    # Filter test data to only include products seen in training
    test_seen_data_dict = {}
    for query, products_list in test_data_dict.items():
        seen_products = [(product_id, label) for product_id, label in products_list
                         if product_id in train_product_ids]
        if seen_products:  # Only include queries that have at least one seen product
            test_seen_data_dict[query] = seen_products

    print(f"Test.seen data: {len(test_seen_data_dict)} queries with at least one seen product")
    print(f"Filtered from {len(test_data_dict)} total test queries")

    # Save test.seen.json
    test_seen_json_path = os.path.join(output_dir, f'esci_{lang}.test.seen.json')
    with open(test_seen_json_path, 'w', encoding='utf-8') as f:
        json.dump(test_seen_data_dict, f, ensure_ascii=False, indent=4)
    print(f"Saved test.seen.json to {test_seen_json_path}")

    # Print summary
    print("\n" + "="*80)
    print("Processing completed successfully!")
    print("="*80)
    print(f"\nGenerated files:")
    print(f"  1. {item_json_path}")
    print(f"  2. {product_id_to_index_path}")
    print(f"  3. {train_json_path}")
    print(f"  4. {test_json_path}")
    print(f"  5. {test_seen_json_path}")

    # Print sample data
    print("\n" + "="*80)
    print("Sample data:")
    print("="*80)
    print(f"\nSample product (index 0):")
    print(json.dumps(indexed_product_info_dict[0], ensure_ascii=False, indent=2))

    sample_query = list(train_data_dict.keys())[0]
    print(f"\nSample query from train data: '{sample_query}'")
    print(f"Products: {train_data_dict[sample_query][:3]}...")  # Show first 3


if __name__ == '__main__':
    # Define paths
    base_dir = Path(__file__).parent.parent
    input_parquet = base_dir / 'data' / 'esci-data' / 'output_20251229' / 'esci_jp_small_version_with_categories.parquet'
    output_directory = base_dir / 'data' / 'esci_jp'

    # Create output directory if needed
    output_directory.mkdir(parents=True, exist_ok=True)

    # Process data
    process_esci_us_data(str(input_parquet), str(output_directory), lang='jp')
