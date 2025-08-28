# A tiny dataset to simulate the real thing.
# In a real project, this would be loaded from a CSV or database.
TRAIN_DATA = [
    # Text, Quality Score (0-1), Task Type
    ("code for sorting", 0.2, "coding"),
    ("Write a Python function that implements an efficient sorting algorithm like Quicksort. Include proper error handling, type hints, and documentation.", 0.9, "coding"),
    ("how to reverse a list", 0.3, "coding"),
    ("Generate a SQL query to find all users who signed up last month and have made at least one purchase.", 0.8, "coding"),
    
    ("tell me a story", 0.1, "creative_writing"),
    ("Write a short, suspenseful story about a detective who discovers a secret in an old library.", 0.9, "creative_writing"),
    ("a poem about the moon", 0.2, "creative_writing"),
    ("Craft a marketing slogan for a new brand of eco-friendly coffee.", 0.7, "creative_writing"),
    
    ("what is machine learning", 0.4, "q_and_a"),
    ("Explain the concept of photosynthesis in simple terms for a fifth-grader.", 0.8, "q_and_a"),
    ("capital of france", 0.2, "q_and_a"),
    ("What were the primary causes of World War I, and what were its main consequences?", 0.9, "q_and_a"),
    
    ("make an image", 0.1, "other"),
    ("analyze this financial data", 0.4, "other"),
    ("is it good?", 0.1, "other"),
]