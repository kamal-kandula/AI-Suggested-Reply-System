import json
from evaluate import check_rules

email = json.loads(open('data/incoming_emails.jsonl').readlines()[0])
print('Testing on:', email['id'], email['category'])
print('Required facts:', email['required_facts'])

order_ref = "the referenced order"
if 'order ' in email['body']:
    order_ref = email['body'].split('order ')[1].split()[0].strip('?')

sample_reply = f"""Hi {email['customer_name'].split()[0]},

I'm really sorry about the trouble this has caused. I understand how frustrating this can be.

I've looked into order {order_ref} and I'll follow up with an update within 24 hours. If needed, we'll expedite a resolution.

Thanks for your patience.

Best,
[Your Name]
"""
result = check_rules(email, sample_reply)
print(json.dumps(result, indent=2))
