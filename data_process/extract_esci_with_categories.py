"""
Extract ESCI dataset with product categories information.

This script processes the Shopping Queries Dataset (ESCI) to:
1. Merge examples with product information
2. Load product categories from multicategory.json (multi-level categories)
3. Filter products that exist in the category mapping
4. Save two versions of processed data as parquet for each language:
   - Version 1: small_version filtered (Task 1 - Query-Product Ranking)
   - Version 2: all versions (large_version included)
5. For both versions, filter test set to only include products from training set
6. Languages: English (us), Spanish (es), Japanese (jp)
7. Multi-level categories are joined with '\t' separator for easy parsing
"""

import json
import pandas as pd
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_category_mapping(category_json_path):
    """
    Load product ID to multi-level category mapping from JSONL file (esci.json).
    Multi-level categories are joined with '\t' separator.

    Args:
        category_json_path (str): Path to esci.json file (JSONL format)

    Returns:
        dict: Mapping of product_id (asin) to multi-level category string
    """
    logger.info(f"Loading category mapping from {category_json_path}")
    category_mapping = {}

    try:
        with open(category_json_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    item = json.loads(line.strip())

                    # Only process product type items
                    if item.get('type') != 'product':
                        continue

                    asin = item.get('asin')
                    categories = item.get('category', [])

                    if asin and categories:
                        # Join multi-level categories with '\t' separator
                        category_str = '\t'.join(categories)
                        category_mapping[asin] = category_str

                    # Log progress every 100k lines
                    if line_num % 100000 == 0:
                        logger.info(f"Processed {line_num} lines, loaded {len(category_mapping)} products with categories")

                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse line {line_num}: {e}")
                    continue

        logger.info(f"Loaded {len(category_mapping)} product categories from {line_num} total lines")
    except Exception as e:
        logger.error(f"Error loading category mapping: {e}")
        raise

    return category_mapping


def load_and_merge_data(examples_path, products_path):
    """
    Load examples and products parquet files and merge them.

    Args:
        examples_path (str): Path to shopping_queries_dataset_examples.parquet
        products_path (str): Path to shopping_queries_dataset_products.parquet

    Returns:
        pd.DataFrame: Merged dataframe with examples and product information
    """
    logger.info("Loading examples parquet file...")
    df_examples = pd.read_parquet(examples_path)
    logger.info(f"Loaded {len(df_examples)} examples")

    logger.info("Loading products parquet file...")
    df_products = pd.read_parquet(products_path)
    logger.info(f"Loaded {len(df_products)} products")

    # Merge examples with products
    logger.info("Merging examples with products...")
    df_merged = pd.merge(
        df_examples,
        df_products,
        how='left',
        left_on=['product_locale', 'product_id'],
        right_on=['product_locale', 'product_id']
    )
    logger.info(f"Merged dataframe shape: {df_merged.shape}")

    return df_merged


def filter_by_language(df, language_code):
    """
    Filter dataset to keep only records for a specific language.

    Args:
        df (pd.DataFrame): Input dataframe with 'product_locale' column
        language_code (str): Language code ('us', 'es', or 'jp')

    Returns:
        pd.DataFrame: Filtered dataframe for the specified language
    """
    logger.info(f"Filtering for language: {language_code}")
    df_filtered = df[df['product_locale'] == language_code].copy()
    logger.info(f"After filtering language {language_code}: {len(df_filtered)} records")
    return df_filtered


def filter_small_version(df):
    """
    Filter dataset to keep only small_version records (Task 1).

    Args:
        df (pd.DataFrame): Input dataframe

    Returns:
        pd.DataFrame: Filtered dataframe with small_version == 1
    """
    logger.info("Filtering for small_version == 1 (Task 1)...")
    df_filtered = df[df['small_version'] == 1].copy()
    logger.info(f"After filtering small_version: {len(df_filtered)} records")
    return df_filtered


def add_category_information(df, category_mapping):
    """
    Add category information to dataframe by matching product_id with category mapping.
    Only keep records where product_id exists in the category mapping and has at least 3 categories.

    Args:
        df (pd.DataFrame): Input dataframe with product_id column
        category_mapping (dict): Mapping of product_id to category list

    Returns:
        pd.DataFrame: Dataframe with added 'category' column (as list), filtered to only include
                     products that exist in the category mapping and have at least 3 categories
    """
    logger.info("Adding category information...")

    # Add category column by mapping product_id - category_mapping should contain lists
    df['category'] = df['product_id'].map(category_mapping)

    # Count records before filtering
    total_before = len(df)

    # Filter to keep only records where category is not null (product exists in mapping)
    df_with_category = df[df['category'].notna()].copy()

    # Count records after first filtering
    with_category = len(df_with_category)

    # Further filter to keep only records where category list has length >= 3
    df_filtered = df_with_category[df_with_category['category'].apply(lambda x: len(x) >= 3)].copy()

    # Count records after final filtering
    total_after = len(df_filtered)
    filtered_out_no_category = total_before - with_category
    filtered_out_insufficient_categories = with_category - total_after

    logger.info(f"Records with category information: {with_category} / {total_before}")
    logger.info(f"Records with at least 3 categories: {total_after} / {with_category}")
    logger.info(f"Records filtered out (no category): {filtered_out_no_category}")
    logger.info(f"Records filtered out (insufficient categories): {filtered_out_insufficient_categories}")

    return df_filtered


# def add_category_information(df, category_mapping):
#     """
#     Add category information to dataframe by matching product_id with category mapping.
#     Only keep records where product_id exists in the category mapping.

#     Args:
#         df (pd.DataFrame): Input dataframe with product_id column
#         category_mapping (dict): Mapping of product_id to category

#     Returns:
#         pd.DataFrame: Dataframe with added 'category' column, filtered to only include
#                      products that exist in the category mapping
#     """
#     logger.info("Adding category information...")

#     # Add category column by mapping product_id
#     df['category'] = df['product_id'].map(category_mapping)

#     # Count records before filtering
#     total_before = len(df)

#     # Filter to keep only records where category is not null (product exists in mapping)
#     df_filtered = df[df['category'].notna()].copy()

#     # Count records after filtering
#     total_after = len(df_filtered)
#     filtered_out = total_before - total_after

#     logger.info(f"Records with category information: {total_after} / {total_before}")
#     logger.info(f"Records filtered out (no category): {filtered_out}")

#     return df_filtered


def filter_test_by_train_products(df):
    """
    Filter test set to only include products that appear in the training set.

    Args:
        df (pd.DataFrame): Input dataframe with 'split' and 'product_id' columns

    Returns:
        pd.DataFrame: Filtered dataframe where test set products are in training set
    """
    logger.info("Filtering test set to only include products from training set...")

    # Get unique products in training set
    train_products = set(df[df['split'] == 'train']['product_id'].unique())
    logger.info(f"Unique products in training set: {len(train_products)}")

    # Split into train and test
    df_train = df[df['split'] == 'train'].copy()
    df_test = df[df['split'] == 'test'].copy()

    # Count before filtering
    test_before = len(df_test)

    # Filter test set to only include products in training set
    df_test_filtered = df_test[df_test['product_id'].isin(train_products)].copy()

    # Count after filtering
    test_after = len(df_test_filtered)
    filtered_out = test_before - test_after

    logger.info(f"Test set records before filtering: {test_before}")
    logger.info(f"Test set records after filtering: {test_after}")
    logger.info(f"Test set records filtered out: {filtered_out}")

    # Combine train and filtered test
    df_filtered = pd.concat([df_train, df_test_filtered], ignore_index=True)
    logger.info(f"Total records after filtering: {len(df_filtered)}")

    return df_filtered


def save_to_parquet(df, output_path):
    """
    Save processed dataframe to parquet file.

    Args:
        df (pd.DataFrame): Dataframe to save
        output_path (str): Path where to save the parquet file
    """
    logger.info(f"Saving processed data to {output_path}...")
    df.to_parquet(output_path, index=False, compression='snappy')
    logger.info(f"Successfully saved {len(df)} records to {output_path}")


def process_language_version(df_merged, category_mapping, language_code, output_dir, version_type='small'):
    """
    Process a specific language and version combination.

    Args:
        df_merged (pd.DataFrame): Merged dataframe with all data
        category_mapping (dict): Product ID to category mapping
        language_code (str): Language code ('us', 'es', or 'jp')
        output_dir (Path): Output directory path
        version_type (str): 'small' for small_version filtered, 'all' for all versions

    Returns:
        tuple: (output_path, processed_dataframe)
    """
    # Filter by language
    df_lang = filter_by_language(df_merged, language_code)

    # Filter by version if needed
    if version_type == 'small':
        df_lang = filter_small_version(df_lang)

    # Add category information
    df_lang_with_categories = add_category_information(df_lang, category_mapping)

    # Filter test set to only include products from training set
    df_lang_filtered = filter_test_by_train_products(df_lang_with_categories)

    # Define output path
    if version_type == 'small':
        output_path = output_dir / f'esci_{language_code}_small_version_with_categories.parquet'
    else:
        output_path = output_dir / f'esci_{language_code}_all_versions_with_categories.parquet'

    # Save to parquet
    save_to_parquet(df_lang_filtered, output_path)

    # Print summary statistics
    logger.info(f"\n{language_code.upper()} - {version_type.upper()} Version Summary:")
    logger.info(f"Final dataset shape: {df_lang_filtered.shape}")
    logger.info(f"Output file: {output_path}")
    logger.info(f"Unique queries: {df_lang_filtered['query_id'].nunique()}")
    logger.info(f"Unique products: {df_lang_filtered['product_id'].nunique()}")
    logger.info(f"Unique categories: {df_lang_filtered['category'].nunique()}")
    logger.info(f"Train/Test split: {df_lang_filtered['split'].value_counts().to_dict()}")

    return output_path, df_lang_filtered


def main():
    """
    Main function to orchestrate the data extraction and processing pipeline.
    Processes and saves two versions for each language: small_version filtered and all versions.
    Languages: English (us), Spanish (es), Japanese (jp)
    """
    # Define paths
    base_data_path = Path(__file__).parent.parent / 'data' / 'esci-data'
    examples_path = base_data_path / 'shopping_queries_dataset_examples.parquet'
    products_path = base_data_path / 'shopping_queries_dataset_products.parquet'
    category_json_path = base_data_path / 'esci.json'

    # Define output directory - save to data/esci-data/output
    output_dir = base_data_path / 'output_20251229'
    output_dir.mkdir(exist_ok=True)

    # Define languages to process
    languages = ['us', 'es', 'jp']
    language_names = {'us': 'English (US)', 'es': 'Spanish (ES)', 'jp': 'Japanese (JP)'}

    # Verify input files exist
    for path in [examples_path, products_path, category_json_path]:
        if not path.exists():
            logger.error(f"Input file not found: {path}")
            raise FileNotFoundError(f"Input file not found: {path}")

    logger.info("=" * 80)
    logger.info("Starting ESCI data extraction with categories")
    logger.info("=" * 80)

    try:
        # Step 1: Load category mapping
        category_mapping = load_category_mapping(category_json_path)

        # Step 2: Load and merge examples with products
        df_merged = load_and_merge_data(examples_path, products_path)

        # Process each language and version combination
        output_files = {}

        for language_code in languages:
            language_name = language_names[language_code]

            # ===== VERSION 1: small_version filtered (Task 1) =====
            logger.info("\n" + "=" * 80)
            logger.info(f"Processing {language_name} - VERSION 1: small_version filtered")
            logger.info("=" * 80)

            output_path_small, _ = process_language_version(
                df_merged, category_mapping, language_code, output_dir, version_type='small'
            )
            output_files[f'{language_code}_small'] = output_path_small

            # ===== VERSION 2: all versions (no small_version filter) =====
            logger.info("\n" + "=" * 80)
            logger.info(f"Processing {language_name} - VERSION 2: all versions (no small_version filter)")
            logger.info("=" * 80)

            output_path_all, _ = process_language_version(
                df_merged, category_mapping, language_code, output_dir, version_type='all'
            )
            output_files[f'{language_code}_all'] = output_path_all

        # Final summary
        logger.info("\n" + "=" * 80)
        logger.info("Processing completed successfully!")
        logger.info("=" * 80)
        logger.info("\nGenerated output files:")
        for key, path in sorted(output_files.items()):
            logger.info(f"  {key}: {path}")

    except Exception as e:
        logger.error(f"Error during processing: {str(e)}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
