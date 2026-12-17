# Security

Report a vulnerability through
[private reporting](https://github.com/kleinpanic/gemma4-ablit/security/advisories/new),
not a public issue.

- The app never sends your Hugging Face token to a rented machine.
- It reads your Brev and Hugging Face logins from their own tools and stores neither.
- Its pinned packages have known advisories that need an untrusted model or dataset. It
  loads only hash-checked Google weights and pinned datasets. Do not reuse its
  environment for other models.

The models answer harmful requests by design. That is not a vulnerability.
