import fitz
import re

def audit_ieee_report():
    doc = fitz.open('ML_FOR_EEE_IEEE.pdf')
    print(f"Total Pages in IEEE PDF: {len(doc)}")
    
    full_text = ""
    page_texts = []
    for i, p in enumerate(doc):
        t = p.get_text()
        page_texts.append(t)
        full_text += f"\n--- PAGE {i+1} ---\n" + t

    with open('ieee_audit_dump.txt', 'w', encoding='utf-8') as f:
        f.write(full_text)

    # 1. Check Equation numbering
    eq_in_text = re.findall(r'\((\d+)\)', full_text)
    print("Found equation numbers in text/equations:", sorted(list(set([int(x) for x in eq_in_text if int(x) < 50]))))

    # 2. Check Table references
    tables_in_text = re.findall(r'Table\s+([I|V|X]+)', full_text)
    print("Found Table references:", set(tables_in_text))

    # 3. Check Figure references
    figs_in_text = re.findall(r'Fig\.\s*(\d+)', full_text)
    print("Found Figure references:", set(figs_in_text))

    # 4. Check for broken unicode or bad placeholders
    bad_tokens = re.findall(r'(\?\?|\[\?\]|\bTBD\b|\bTODO\b|\bxxx\b||\ufffd)', full_text)
    print("Found bad tokens / placeholders:", set(bad_tokens))

    # 5. Check specific technical numbers:
    # 5004, 4003, 500, 501, 14.08, 0.9808, 144k, 92.5%, 32-bit, 1.45, 0.98, 1.18
    num_checks = [
        ('5,004', 'Dataset total'),
        ('4,003', 'Train split'),
        ('500', 'Val split'),
        ('501', 'Test split'),
        ('14.08', 'XGBoost MAPE'),
        ('0.9808', 'XGBoost Spearman rho'),
        ('144,000', 'Scale test cells'),
        ('92.5', 'Scale error %'),
        ('1.45', 'Ripple true power'),
        ('0.98', 'Brent-Kung true power'),
        ('1.18', 'XGBoost predicted power'),
        ('47', 'Adder power difference %')
    ]
    print("\nChecking numerical consistency across the paper:")
    for num, label in num_checks:
        count = full_text.count(num)
        print(f"  {label} ('{num}'): {count} occurrences")

    # 6. Check citations [1] to [10]
    print("\nChecking citations [1] to [10] in body text:")
    for c in range(1, 11):
        c_str = f"[{c}]"
        count = full_text.count(c_str)
        print(f"  Citation {c_str}: {count} occurrences")

if __name__ == '__main__':
    audit_ieee_report()

