![TRIDENT](assets/trident-logo.svg)
# 
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview
This repository contains code for the TRIDENT web application available through [TRIDENT - predicting chemical ecotoxicity using AI](https://trident.serve.scilifelab.se/), associated with the publications [Transformers enable accurate prediction of acute and chronic chemical toxicity in aquatic organisms](https://www.science.org/doi/10.1126/sciadv.adk6669) and [Assessing chemical toxicity across Eukaryota using multimodal transformers](https://biorxiv.org/content/10.64898/2026.09.23.753795) (*preprint*).

See also: [TRIDENT](https://github.com/StyrbjornKall/TRIDENT) & [TRIDENT-2](https://github.com/StyrbjornKall/TRIDENT_2)

## How to Use
Please refer to our hosted web application: [TRIDENT - predicting chemical ecotoxicity using AI](https://trident.serve.scilifelab.se/).

If you do wish to run this streamlit application locally, either clone this repo or fetch the Docker image available in Docker hub.

Clone this repository:
```bash 
git clone https://github.com/StyrbjornKall/TRIDENT_application 
```

## Build Docker Container
This repo is designed to become a Docker container. Follow instructions:

Build container:
```docker
docker build -t streamlit-app-trident-serve-v1 .
```

Run container:
```docker
docker run -p 8501:8501 streamlit-app-trident-serve-v1
```

Rename container for push:
```docker
docker tag streamlit-app-trident-serve-v1 styrbjornk/streamlit-app-trident-serve-v1
```



## Making a new release
Releases are made with the manual GitHub Action [Build Docker Container](.github/workflows/build-docker.yml) (`.github/workflows/build-docker.yml`). It builds the Docker image, pushes it to Docker Hub and creates a GitHub release. It never runs automatically.

1. Merge the changes to be released into `master` and push. The release is tagged on the default branch, so unmerged work on a feature branch will not be part of the release tag.
2. Make sure the repository has the Docker Hub credentials configured under *Settings → Secrets and variables → Actions*: the variable `DOCKERHUB_USERNAME` and the secret `DOCKERHUB_TOKEN`.
3. Go to the *Actions* tab on GitHub, select **Build Docker Container** and click **Run workflow**.
4. Choose the branch (normally `master`) and enter the **image name**, e.g. `streamlit-app-trident-serve-v4.3`. The image name is also used as the Docker Hub tag and as the name of the GitHub release/tag, so use a new, unique name for every release (the default is the previous release name).
5. Click **Run workflow** and wait for the run to finish. The build is slow because the prediction-reliability data (~330 MB) is downloaded and baked into the image.

When the run has finished:
- the image is available on Docker Hub as `<DOCKERHUB_USERNAME>/<image name>` (`docker pull ...`),
- a GitHub release named after the image is created, linking to the workflow run, where the image can also be downloaded as a tarball artifact (`image.tar`, `docker load -i image.tar`),
- deploy the new image on [SciLifeLab Serve](https://serve.scilifelab.se/) by pointing the app at the new Docker Hub image name.

To test the image before releasing, build and run it locally as described in [Build Docker Container](#build-docker-container).
