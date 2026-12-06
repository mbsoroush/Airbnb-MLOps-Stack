# Docker image sizes

Measured with `docker images` on the development machine (`scripts/compare_images.sh`).
Neither image contains a model.

| Image | Dockerfile | Size |
|---|---|---|
| naive | `Dockerfile.api.naive` | 3,258 MB |
| optimized (multi-stage) | `Dockerfile.api` | 787 MB |

The optimized image is about 76% smaller.

## Analysis

The multi-stage image starts from `python:3.11-slim` and copies only the installed packages
from the builder stage, so the pip cache, build files and tools never reach the final image.
`.dockerignore` keeps data, tests, notebooks and local model files out of the build. The naive
image uses the full `python:3.11` base (compilers and headers), copies the whole project with
`COPY . .` and keeps the pip cache. The smaller image pulls and starts faster, and it has fewer
packages that could carry vulnerabilities.
