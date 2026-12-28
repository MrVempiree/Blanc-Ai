# Security Policy

## Reporting a vulnerability

If you find a security issue in Blanc-Ai, please report it privately by
email to mrvempiree@gmail.com with a clear description and steps to
reproduce. Please do not open a public issue for security reports.

You will get an acknowledgement, and valid reports are credited in the
project history once a fix is released.

## Scope

This policy covers the code in this repository. Blanc-Ai is a learning
model trained from scratch; model output quality issues are not security
vulnerabilities, but unsafe code paths (for example, unsafe loading of
checkpoints or data files) are in scope.

## Safe use

- Only load checkpoints and data files from sources you trust.
- Never commit API keys, tokens, or other secrets to this repository.
