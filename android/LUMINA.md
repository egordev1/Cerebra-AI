# Synthesis Lumina — online edition

Lumina is Cerebra AI's main chat interface. It uses Cloudflare Workers AI's hosted `@cf/qwen/qwen3.8-27b` model, rather than the Nano/Mini/Core experimental weights. Those experiments remain in the repository and their training is independent.

## Connection
- Create a Cloudflare account on the Workers Free plan.
- Workers AI → Use REST API → Create a Workers AI API Token (permissions Workers AI Read and Edit; scoped to the intended account). Copy the Account ID as well.
- Enter the two values in Lumina settings on the phone. Do not send the token to another person or commit it to GitHub. It is encrypted with AndroidKeyStore and is never bundled in the APK.
- Chat sends the current text and a bounded recent context only to the official Cloudflare HTTPS inference endpoint. History stays in the app; no GitHub chat storage. No automatic retries or paid upgrade.
- The documented free allowance is 10,000 Neurons per day; limits reset at 00:00 UTC. On the Free plan, requests stop when the allowance runs out. The model may make mistakes. Availability and quotas are provider-dependent.

Model: https://developers.cloudflare.com/workers-ai/models/qwen3.8-27b/
Free tier: https://developers.cloudflare.com/workers-ai/platform/pricing/
Data use: https://developers.cloudflare.com/workers-ai/platform/data-usage/
API setup: https://developers.cloudflare.com/workers-ai/get-started/rest-api/
