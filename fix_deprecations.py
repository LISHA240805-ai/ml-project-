#!/usr/bin/env python3
"""Fix Streamlit deprecation warnings"""

with open('drug_response_app.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace deprecated use_container_width parameter
content = content.replace('use_container_width=True', "width='stretch'")
content = content.replace('use_container_width=False', "width='content'")

with open('drug_response_app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('✅ Fixed all use_container_width deprecation warnings!')
