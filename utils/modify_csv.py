import pandas as pd

# Read the CSV file
df = pd.read_csv("../dataset/job_descriptions.csv")

# Define the replacement function
def replace_qualification(qualification):
    # A missing qualification (empty cell -> NaN in pandas, or an empty
    # string) must fail loudly: indexing it crashed the whole conversion,
    # and silently mapping it to 0 would label it as a PhD downstream
    # (education_levels[0] == "PHD degree" in Job_Description_Improved_AI.csv.py).
    if not isinstance(qualification, str) or not qualification.strip():
        raise ValueError(f"Missing or invalid qualification: {qualification!r}")
    # Ignore surrounding whitespace and case: " bachelor" or "master"
    # used to fall through to 0 (PhD) instead of 1 / 2.
    first_letter = qualification.strip()[0].upper()
    if first_letter == 'B':
        return 1
    elif first_letter == 'M':
        return 2
    else:
        return 0  # PhD / doctorate and anything else, as before

# Apply the replacement function to the "Qualifications" column
df["Qualifications"] = df["Qualifications"].apply(replace_qualification)

# Keep only the "Job Description" and "Qualifications" columns
df = df[["Job Description", "Qualifications"]]

# Save the modified DataFrame to a new CSV file
df.to_csv("../dataset/updated_job_descriptions.csv", index=False)

print("Replacement completed. Check the output file: ../dataset/updated_job_descriptions.csv")