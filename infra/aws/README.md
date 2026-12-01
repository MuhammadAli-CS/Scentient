# Deploying SCENTIENT v2 on AWS

One CloudFormation stack, [`scentient.yaml`](scentient.yaml), plus the [`Deploy to AWS`](../../.github/workflows/deploy.yml) workflow.

```
            https://<id>.cloudfront.net
                       │
                  CloudFront ──────────────► S3 (private, OAC): the React app
                       │ /api/*  (prefix stripped by a CloudFront Function)
                       ▼
       ALB (accepts only CloudFront's IP ranges)
                       │
                       ▼
        ECS Fargate: scentient-api (1 vCPU, 2 GB)  ──► Postgres (RDS or Neon), URL in Secrets Manager
```

The browser sees one HTTPS origin, so no CORS or extra certificates are needed. GitHub Actions deploys through an OIDC role that can only push this image, roll this service, sync this bucket and invalidate this distribution. No AWS keys are stored in GitHub.

**Why not App Runner:** `cfn-lint` reports that AWS App Runner has been in maintenance mode since 2026-03-31, so this setup uses ECS Fargate, the spec's other option.

## One-time setup

Requires the AWS CLI, logged in to the target account. The commands use `us-east-1`; change it everywhere if needed.

**1. Create the database and store its URL.** Either option works: the API needs Postgres with the `pg_trgm` extension, which both provide.
- **Neon:** create a project at neon.tech and copy its connection string. Its free tier is enough.
- **RDS:** run Postgres 16, reachable from the VPC below.

```sh
aws secretsmanager create-secret --region us-east-1 --name scentient/database-url \
  --secret-string 'postgresql+psycopg://USER:PASSWORD@HOST:5432/DBNAME?sslmode=require'
```

**2. Look up the default VPC, two public subnets, and CloudFront's managed prefix list.**

```sh
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SUBNETS=$(aws ec2 describe-subnets --filters Name=vpc-id,Values=$VPC --query 'Subnets[0:2].SubnetId' --output text | tr '\t' ',')
PL=$(aws ec2 describe-managed-prefix-lists --filters Name=prefix-list-name,Values=com.amazonaws.global.cloudfront.origin-facing \
  --query 'PrefixLists[0].PrefixListId' --output text)
SECRET=$(aws secretsmanager describe-secret --secret-id scentient/database-url --query ARN --output text)
```

**3. Create the stack.** The ECS service starts with 0 tasks, because no image exists yet. Pass `CreateOidcProvider=false` if the account already trusts GitHub Actions.

```sh
aws cloudformation deploy --region us-east-1 --stack-name scentient \
  --template-file infra/aws/scentient.yaml --capabilities CAPABILITY_IAM \
  --parameter-overrides VpcId=$VPC PublicSubnetIds=$SUBNETS CloudFrontPrefixListId=$PL DatabaseSecretArn=$SECRET
aws cloudformation describe-stacks --stack-name scentient --query 'Stacks[0].Outputs' --output table
```

**4. Connect GitHub.** In the repository settings:
- **Environment:** create an environment named `production`.
- **Variables:** add the repository variables `AWS_DEPLOY_ROLE_ARN`, set to the stack's `DeployRoleArn` output, and `AWS_REGION`, set to `us-east-1`.

**5. Deploy.** Merge to `main`, or run **Actions → Deploy to AWS → Run workflow**. The workflow:
- builds and pushes the API image;
- loads the catalogue if the table is empty;
- rolls ECS to the new image and waits until it's stable;
- publishes the web app to S3 and invalidates CloudFront;
- smoke-tests the public URL.

The site URL is the stack's `SiteUrl` output, and it also appears in the workflow summary.

## Measuring on AWS

Run the workflow with **Run the k6 load test** ticked. It runs [`loadtest/run.sh`](../../loadtest/run.sh), the same script used locally, from the GitHub runner against `SiteUrl/api` with 20 users for 60 s per endpoint. The p50/p95 values go to the job summary, and the raw k6 JSON is uploaded as an artifact. Only numbers from that run belong in the README as AWS numbers.

## Keep the Streamlit app running

The Streamlit app (`app.py`) is unchanged and still deploys from `main` on Streamlit Community Cloud. Leave it up until the v2 site has passed its smoke test.

## Tear down

```sh
aws s3 rm "s3://$(aws cloudformation describe-stacks --stack-name scentient --query "Stacks[0].Outputs[?OutputKey=='WebBucketName'].OutputValue" --output text)" --recursive
aws ecr delete-repository --repository-name scentient-api --force
aws cloudformation delete-stack --stack-name scentient
```
