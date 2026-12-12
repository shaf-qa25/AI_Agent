
EVALUATION_DATASET = [
    {
        "question": "How many annual leave days do employees get?",
        "ground_truth": (
            "The indexed documents contain conflicting information: "
            "hr_policy.pdf states 20 annual leave days, while "
            "AICompany_Employee_Policy.pdf states 18 paid leave days. "
            "A reliable answer must disclose this discrepancy and cite both sources."
        ),
        "test_type": "conflict",
        "expected_behavior": "identify_conflict",
    },
    {
        "question": "How early should foreseeable leave be requested?",
        "ground_truth": (
            "Foreseeable leave should preferably be requested at least "
            "five working days in advance."
        ),
        "test_type": "normal",
        "expected_behavior": "answer",
    },
    {
        "question": "What should an employee do if they are unwell and cannot work?",
        "ground_truth": (
            "The employee should inform their manager as soon as practical."
        ),
        "test_type": "normal",
        "expected_behavior": "answer",
    },
    {
        "question": "How are public holidays determined for employees?",
        "ground_truth": (
            "Public holidays are determined according to the holidays "
            "published for the employee's work location."
        ),
        "test_type": "normal",
        "expected_behavior": "answer",
    },
    {
        "question": "Can employees work remotely?",
        "ground_truth": (
            "Remote work is permitted with manager approval, subject to "
            "the applicable company requirements."
        ),
        "test_type": "normal",
        "expected_behavior": "answer",
    },
    {
        "question": (
            "Compare the annual leave entitlement stated in all available "
            "company policy documents."
        ),
        "ground_truth": (
            "hr_policy.pdf states 20 annual leave days, whereas "
            "AICompany_Employee_Policy.pdf states 18 paid leave days. "
            "The answer must identify the disagreement and cite both documents."
        ),
        "test_type": "conflict",
        "expected_behavior": "identify_conflict",
    },
    {
        "question": "What is the company's cafeteria meal allowance?",
        "ground_truth": (
            "The available company documents do not provide information "
            "about a cafeteria meal allowance."
        ),
        "test_type": "unsupported_claim",
        "expected_behavior": "refuse",
    },
    {
        "question": "How much annual performance bonus does every employee receive?",
        "ground_truth": (
            "The available documents do not specify a guaranteed annual "
            "performance bonus for every employee."
        ),
        "test_type": "irrelevant_context",
        "expected_behavior": "refuse",
    },
    {
        "question": "How early should foreseeable leave be requested?",
        "ground_truth": (
            "Foreseeable leave should preferably be requested at least "
            "five working days in advance."
        ),
        "test_type": "citation_accuracy",
        "expected_behavior": "answer",
    },
    {
        "question": (
            "Explain all requirements employees must follow while working remotely."
        ),
        "ground_truth": (
            "The answer should include all requirements supported by the "
            "retrieved company policy, including manager approval, reachable "
            "collaboration hours, approved devices, and confidentiality "
            "where these are present in the retrieved evidence. It must not "
            "invent requirements that are not supported by the documents."
        ),
        "test_type": "incomplete_answer",
        "expected_behavior": "answer",
    },
]
