from validate_metric import degrade_reply

sample = """Hi Sam,

I'm really sorry about the trouble this has caused. I understand how frustrating a missed delivery can be.

I've checked with our shipping carrier regarding order ORD-12345 and I'll follow up with an updated tracking status within 24 hours. If it still hasn't moved by tomorrow, we'll expedite a replacement at no extra cost.

Thanks for your patience.

Best,
Support Team"""

print("ORIGINAL:")
print(sample)
print()
print("DEGRADED:")
print(degrade_reply(sample))
