import re

def clean_text(text: str) -> str:
    """
    Cleans raw invoice text by lowercasing, removing special characters
    (except spaces and basic alphanumeric characters), and removing extra spaces.
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Replace newlines, tabs, and carriage returns with space
    text = re.sub(r'[\r\n\t]+', ' ', text)
    
    # Keep alphanumeric characters, spaces, hyphens, and slashes
    text = re.sub(r'[^a-z0-9\s/\-_]', '', text)
    
    # Remove duplicate spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
