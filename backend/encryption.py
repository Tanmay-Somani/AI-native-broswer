import os
from cryptography.fernet import Fernet

KEY_FILE = "secret.key"

def generate_key():
    """Generates a key and saves it into a file."""
    key = Fernet.generate_key()
    with open(KEY_FILE, "wb") as key_file:
        key_file.write(key)
    print(f"Encryption key generated and saved to {KEY_FILE}.")
    return key

def load_key():
    """Loads the key from the current directory."""
    if not os.path.exists(KEY_FILE):
        return generate_key()
    return open(KEY_FILE, "rb").read()

# Load the key or generate a new one on startup
key = load_key()
cipher_suite = Fernet(key)

def encrypt_text(text: str) -> str:
    """Encrypts a string and returns it as a string."""
    if not text:
        return ""
    encrypted_bytes = cipher_suite.encrypt(text.encode())
    return encrypted_bytes.decode()

def decrypt_text(encrypted_text: str) -> str:
    """Decrypts a string and returns it."""
    if not encrypted_text:
        return ""
    try:
        decrypted_bytes = cipher_suite.decrypt(encrypted_text.encode())
        return decrypted_bytes.decode()
    except Exception:
        # Handle cases where the text might not be encrypted
        return encrypted_text