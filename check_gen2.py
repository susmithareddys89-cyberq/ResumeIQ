with open(r'C:\\Users\\Susmitha Reddy\\OneDrive\\Desktop\\new project\\ResumeIQ\\backend\\ai_generator_ui.py', 'r') as f:
    lines = f.readlines()
# Show context around each st.stop
for i, line in enumerate(lines, 1):
    if 'st.stop()' in line:
        print(f'=== Line {i}: st.stop() ===')
        # Show 10 lines before and after
        start = max(0, i-11)
        end = min(len(lines), i+5)
        for j in range(start, end):
            print(f'{j+1}: {lines[j].rstrip()}')
        print()