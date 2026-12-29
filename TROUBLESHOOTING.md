# Troubleshooting

This guide covers common problems when running the advanced hybrid RAG web app and API.

## The app does not start

Check that dependencies from requirements.txt are installed in the active Python environment, that your Python version matches the project guidance in the README and pyproject.toml, and that no other process is using the configured port. If you use Docker, rebuild the image after dependency or configuration changes.

## Environment variables are not picked up

Copy .env.example to a local environment file, fill in your own values and restart the app after changing them. Never commit real API keys or secrets. Check for spelling mistakes in variable names.

## Documents are not found in answers

Confirm the document was uploaded or indexed successfully, that it is in a supported format and that the data folder or index used by the running app is the one you updated. Try a question that uses words from the document to test retrieval.

## Answers are slow or time out

Large documents, cold model loading and network calls to model providers can add delay. Check provider status and rate limits, reduce document size for a test run and review logs for retries or timeout messages.

## Answers do not match the source documents

Reindex after changing documents, check retrieval and ranking settings in the README and test with a small document where the expected answer is clear. Report the question, the relevant source excerpt and the answer you received, with private data removed.

## Still stuck?

Read SUPPORT.md for support routes, search existing GitHub issues and include your operating system, Python version, run command, full error message and a small reproducible example in any new issue.
