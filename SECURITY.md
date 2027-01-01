# Security policy

## Supported version

Security fixes target the latest V1.0 release and the main branch. The application is an experimental local GPU benchmarking tool.

## Reporting vulnerabilities

Use the repository's [Security tab](https://github.com/sourish-codes/Aetherion/security) and the private vulnerability reporting option if available. Do not post exploit details, credentials, or private system information in a public issue. If private reporting is unavailable, open a minimal issue asking the maintainer to establish a private reporting channel, with no exploit details.

Include the affected version or commit, environment, a minimal reproduction, observed impact, and any proposed mitigation. Remove secrets and identifying information from logs.

## Deployment model

- The HTTP server binds only to loopback. It rejects non-local Host headers and foreign Origin headers, including cross-site browser requests.
- Experiment names, sizes, and repetition counts are bounded. The API launches registered, bundled kernels; it does not accept arbitrary CUDA source from users.
- Request bodies are limited, static assets are allowlisted, and the interface uses a Content Security Policy.
- Runtime history is local, bounded, and excluded from version control. Dependencies and NVIDIA drivers require regular security updates.

Do not expose the unauthenticated local server to the internet or a shared network. Public source publication does not constitute a public application deployment.
