import re

def parse_html_tags(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    depth = 0
    tags = []
    
    for i, line in enumerate(lines):
        ln = i + 1
        # Find all open/close tags for div
        matches = re.finditer(r'<(/?div)(?:\s|>|/)', line)
        for match in matches:
            tag = match.group(1)
            if tag == 'div':
                depth += 1
                tags.append((ln, 'open'))
                print(f"Line {ln:3d}: OPEN  div | depth = {depth}")
            elif tag == '/div':
                depth -= 1
                tags.append((ln, 'close'))
                print(f"Line {ln:3d}: CLOSE div | depth = {depth}")
                
    print(f"\nFinal Depth: {depth}")

if __name__ == "__main__":
    parse_html_tags("./app/static/index.html")
