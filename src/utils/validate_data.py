import great_expectations as gx
from typing import Tuple, List
import pandas as pd


def validate_telco_data(df) -> Tuple[bool, List[str]]:
    """
    This function implements critical data validation checks that data
    must pass before going into the ml,
    It validates data integrity, business logic, and statistical properties of the data,
    that the model expects.
    """

    print("Validating data...")
    df = df.assign(TotalCharges=pd.to_numeric(df["TotalCharges"], errors="coerce"))
    # Create an ephemeral GX 1.0+ context and pandas batch
    context = gx.get_context(mode="ephemeral")
    data_source = context.data_sources.add_pandas("pandas_source")
    data_asset = data_source.add_dataframe_asset(name="telco_asset")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("telco_batch")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

    # Build the expectation suite
    suite = gx.ExpectationSuite(name="telco_validation_suite")

    # ===== Validating Columns ======
    print("Validating columns...")

    # customerID must exist and not be null
    suite.add_expectation(gx.expectations.ExpectColumnToExist(column="customerID"))
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(column="customerID")
    )

    # Core features
    suite.add_expectation(gx.expectations.ExpectColumnToExist(column="gender"))
    suite.add_expectation(gx.expectations.ExpectColumnToExist(column="Partner"))
    suite.add_expectation(gx.expectations.ExpectColumnToExist(column="Dependents"))

    # Service features (essential for churn analysis)
    suite.add_expectation(gx.expectations.ExpectColumnToExist(column="PhoneService"))
    suite.add_expectation(gx.expectations.ExpectColumnToExist(column="InternetService"))
    suite.add_expectation(gx.expectations.ExpectColumnToExist(column="Contract"))

    # Financial features (key churn predictors)
    suite.add_expectation(gx.expectations.ExpectColumnToExist(column="MonthlyCharges"))
    suite.add_expectation(gx.expectations.ExpectColumnToExist(column="TotalCharges"))
    suite.add_expectation(gx.expectations.ExpectColumnToExist(column="tenure"))

    # Contract & Internet types must be valid (business constraints)
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="Contract", value_set=["Month-to-month", "One year", "Two year"]
        )
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="InternetService", value_set=["DSL", "Fiber optic", "No"]
        )
    )

    # === NUMERIC RANGE VALIDATION ===
    print("Validating numeric properties...")

    # Tenure should be reasonable (max ~10 years = 120 months for telecom)
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="tenure", min_value=0, max_value=120
        )
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="MonthlyCharges", min_value=0, max_value=200
        )
    )

    # No nulls in critical numeric features
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(column="tenure")
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(column="MonthlyCharges")
    )

    # === DATA CONSISTENCY CHECKS ===
    print("Validating data consistency...")

    # Total charges should generally be >= Monthly charges (except for very new customers)
    suite.add_expectation(
        gx.expectations.ExpectColumnPairValuesAToBeGreaterThanB(
            column_A="TotalCharges",
            column_B="MonthlyCharges",
            or_equal=True,
            mostly=0.95,
        )
    )

    # === RUN VALIDATION SUITE ===
    print("Running complete validation suite...")
    results = batch.validate(suite)

    # === PROCESS RESULTS ===
    failed_expectations = []
    for r in results.results:
        if not r.success:
            exp_type = r.expectation_config.type
            col = r.expectation_config.kwargs.get("column", "pair_check")
            failed_expectations.append(f"{exp_type} ({col})")

    # Print validation summary
    total_checks = len(results.results)
    passed_checks = sum(1 for r in results.results if r.success)
    failed_checks = total_checks - passed_checks

    if results.success:
        print(f"Data validation passed: {passed_checks}/{total_checks} checks passed.")
    else:
        print(f"Data validation failed: {failed_checks}/{total_checks} checks failed.")
        print(f"Failed expectations: {failed_expectations}")

    return results.success, failed_expectations
