# Configuration & Deployment

## Configuration

* **Catalog & Model Service Settings:** Set `DMM_BASE_URL` to the target catalog (for example, the dev catalog prior to running dataset ingestion) and configure `SCAYLE_*` variables so dataset summaries and MathE document OCR run on the SCAYLE model service.

* **Legacy Backend Note:** Images up to `v0.4.47` used Amazon Bedrock for dataset summaries (and for OCR when `MATHE_OCR_BACKEND=bedrock`); later images do not read `MATHE_OCR_BACKEND` or `AWS_*` settings.

## Dev Deployment

1. Tag the verified source commit to build an API image via the [Docker publish workflow](https://github.com/datagems-eosc/dataset-recsys/actions/workflows/docker-publish.yml).


2. Update the image reference in the [dev deployment repository](https://github.com/datagems-eosc/dataset-recsys-deployment-dev) and roll it out to the dev API deployment while preserving existing cluster configuration and storage mounts.


3. Set `DMM_BASE_URL` and `SCAYLE_*` before running dataset ingestion.


4. Verify the deployment by checking `/dataset-recsys/health` for Qdrant connectivity and `/dataset-recsys/docs` for the served API reference, and test recommendation requests using the [MathE testing guide](mathe_recsys_testing.md).



## Production Deployment

1. **Prepare Code:** Clone [`datagems-eosc/dataset-recsys`](https://github.com/datagems-eosc/dataset-recsys/tree/main) and [`datagems-eosc/dataset-recsys-deployment-prod`](https://github.com/datagems-eosc/dataset-recsys-deployment-prod), then commit and push your tag:


```bash
git add .
git commit -m "your commit message"
git push
git tag vx.y.z
git push origin vx.y.z

```


2. **Build Image:** Track the image build in the [GitHub Actions tab](https://github.com/datagems-eosc/dataset-recsys/actions) until complete.


3. **Update Deployment Repo:** Switch to `main` and pull the latest changes in your local deployment checkout:


```bash
git checkout main
git pull

```


4. **Update API Image Tag:** In `deployment_api/dataset-recsys-api.deployment.yaml` (around line 31), update the image tag to match your release:


```yaml
image: ghcr.io/datagems-eosc/dataset-recsys-api:{tag}

```


5. **Apply to Cluster:** Point `KUBECONFIG` to your kubeconfig file and apply the manifest:


```bash
export KUBECONFIG=~/path/to/.kubeconfig
kubectl apply -f dataset-recsys-api.deployment.yaml

```


6. **Monitor Rollout:** Watch the pods until the new pod is running and the previous one terminates:


```bash
kubectl get pods -n athenarc -l app=dataset-recsys-api -o wide

```
