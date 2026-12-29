with open(r'C:\Users\Susmitha Reddy\OneDrive\Desktop\new project\ResumeIQ\backend\ai_generator_ui.py', 'r') as f:
    content = f.read()
import re
# Find all st.stop occurrences
for i, line in enumerate(content.split('\n'), 1):
    if 'st.stop' in line:
        print(f'Line {i}: {line.strip()}')