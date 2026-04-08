import * as cdk from "aws-cdk-lib";
import * as s3 from "aws-cdk-lib/aws-s3";
import * as ecr from "aws-cdk-lib/aws-ecr";
import * as eks from "aws-cdk-lib/aws-eks";
import * as ec2 from "aws-cdk-lib/aws-ec2";
import * as iam from "aws-cdk-lib/aws-iam";
import { Construct } from "constructs";

export class HopperGenStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props?: cdk.StackProps) {
    super(scope, id, props);

    // =========================================================================
    // S3 — shared image storage (Modal + EKS both write here)
    // =========================================================================
    const galleryBucket = new s3.Bucket(this, "HopperGallery", {
      bucketName: `hopper-gallery-${this.account}`,
      removalPolicy: cdk.RemovalPolicy.RETAIN,
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      encryption: s3.BucketEncryption.S3_MANAGED,
      cors: [
        {
          allowedMethods: [s3.HttpMethods.GET],
          allowedOrigins: ["*"],
          allowedHeaders: ["*"],
        },
      ],
    });

    // =========================================================================
    // ECR — container registries (one per service)
    // This stores the images of the FE / BE, that EKS Pods run
    // =========================================================================
    const apiRepo = new ecr.Repository(this, "HopperGenApi", {
      repositoryName: "hopper-gen-api",
      removalPolicy: cdk.RemovalPolicy.DESTROY,
      lifecycleRules: [
        {
          maxImageCount: 5,
          description: "Keep last 5 images",
        },
      ],
    });

    const webRepo = new ecr.Repository(this, "HopperGenWeb", {
      repositoryName: "hopper-gen-fe",
      removalPolicy: cdk.RemovalPolicy.DESTROY,
      lifecycleRules: [
        {
          maxImageCount: 5,
          description: "Keep last 5 images",
        },
      ],
    });

    // =========================================================================
    // EKS Cluster (STUBBED — uncomment when ready to deploy)
    // =========================================================================
    // The EKS cluster + node groups are the expensive part.
    // GPU node group (g5.xlarge) is ~$1/hr.
    // Uncomment when ready to actually deploy.
    //
    // const cluster = new eks.Cluster(this, 'HopperGenCluster', {
    //   clusterName: 'hopper-gen',
    //   version: eks.KubernetesVersion.V1_31,
    //   defaultCapacity: 0, // We'll add node groups explicitly
    // });
    //
    // // CPU node group — for frontend + system pods
    // cluster.addNodegroupCapacity('CpuNodes', {
    //   instanceTypes: [new ec2.InstanceType('t3.medium')],
    //   minSize: 1,
    //   maxSize: 3,
    //   desiredSize: 2,
    //   diskSize: 50,
    //   labels: { 'workload': 'general' },
    // });
    //
    // // GPU node group — for backend inference pods
    // cluster.addNodegroupCapacity('GpuNodes', {
    //   instanceTypes: [new ec2.InstanceType('g5.xlarge')], // 1x A10G GPU
    //   minSize: 0,
    //   maxSize: 2,
    //   desiredSize: 1,
    //   diskSize: 100, // Need space for model weights
    //   labels: { 'workload': 'gpu' },
    //   taints: [
    //     {
    //       key: 'nvidia.com/gpu',
    //       value: 'true',
    //       effect: eks.TaintEffect.NO_SCHEDULE,
    //     },
    //   ],
    // });
    //
    // // Grant the backend pods access to S3
    // const backendSA = cluster.addServiceAccount('BackendSA', {
    //   name: 'hopper-gen-api',
    //   namespace: 'hopper-gen',
    // });
    // galleryBucket.grantReadWrite(backendSA);
    //
    // // Install AWS Load Balancer Controller (creates ALBs from k8s Ingress resources)
    // cluster.addHelmChart('AwsLbController', {
    //   chart: 'aws-load-balancer-controller',
    //   repository: 'https://aws.github.io/eks-charts',
    //   namespace: 'kube-system',
    //   values: {
    //     clusterName: cluster.clusterName,
    //     serviceAccount: { create: false, name: 'aws-load-balancer-controller' },
    //   },
    // });

    // =========================================================================
    // Outputs
    // =========================================================================
    new cdk.CfnOutput(this, "GalleryBucketName", {
      value: galleryBucket.bucketName,
      description: "S3 bucket for generated images",
    });

    new cdk.CfnOutput(this, "ApiRepoUri", {
      value: apiRepo.repositoryUri,
      description: "ECR repo for backend API container",
    });

    new cdk.CfnOutput(this, "WebRepoUri", {
      value: webRepo.repositoryUri,
      description: "ECR repo for frontend web container",
    });
  }
}
