import json
from extractor import extract_resume_info

case_1_resume = "John Doe\nEmail: john.doe@gmail.com\nPhone: 9876543210\nExperience:\n5 years working with Python and Django.\nSkills:\nPython, Django, SQL, Machine Learning"
case_2_resume = "Jane Smith\nEmail: jane.smith@example.com\nExperience:\n3 years as a Frontend Developer.\nSkills:\nReact, TypeScript, CSS"
case_3_resume = "Rahul Verma\nEmail: rahul.v@domain.com\nPhone: 9123456789\nEducation: B.Tech in Computer Science\nSkills:\nJava, Spring Boot, MySQL"

def run_tests():
    for title, text in [
        ("Case 1: Complete Resume", case_1_resume),
        ("Case 2: Missing Phone", case_2_resume),
        ("Case 3: No Experience Mentioned", case_3_resume),
    ]:
        print(f"--- {title} ---")
        print(json.dumps(extract_resume_info(text), indent=2))

    assert extract_resume_info(case_1_resume)["name"] == "John Doe"
    assert extract_resume_info(case_2_resume)["phone"] == "not_available"
    assert extract_resume_info(case_3_resume)["total_experience_years"] == "not_available"
    print("All test cases passed successfully!")

if __name__ == "__main__":
    run_tests()
    
