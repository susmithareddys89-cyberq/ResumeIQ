with open(r'C:\\Users\\Susmitha Reddy\\OneDrive\\Desktop\\new project\\ResumeIQ\\backend\\ai_generator_ui.py', 'r') as f:
    lines = f.readlines()
# Show the start of the function and the JD check
for i, line in enumerate(lines[210:280], 210):
    print(f'{i}: {line.rstrip()}')