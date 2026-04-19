AWS IoT Core Certificates
=========================

To run the simulator against AWS IoT Core, three files are required:

  AmazonRootCA1.pem     (Amazon Root CA - publicly available, included)
  device.pem.crt        (Per-device X.509 certificate - NOT INCLUDED)
  private.pem.key       (Per-device private key - NOT INCLUDED)

The device certificate and private key are deliberately excluded from
this submission for security reasons. Anyone with access to private.pem.key
could impersonate the device and publish arbitrary telemetry to the
AWS account.

To obtain working certificates:
  1. Create an AWS IoT Thing in AWS Console
  2. Generate a new X.509 certificate for the Thing
  3. Attach an IoT Policy granting iot:Connect and iot:Publish
     permissions, scoped to the topic 'home/energy/telemetry'
  4. Download the .crt and .key files and place them in this folder
  5. Reference them in config.py (CERT and KEY paths)

Security note:
  - Certificates are per-device credentials with topic-scoped permissions
  - They follow the principle of least privilege
  - Regular rotation (annual) is recommended for production
