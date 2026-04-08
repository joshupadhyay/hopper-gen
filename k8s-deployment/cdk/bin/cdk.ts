#!/usr/bin/env node
import "source-map-support/register";
import * as cdk from "aws-cdk-lib";
import { HopperGenStack } from "../lib/cdk-stack";

const app = new cdk.App();
new HopperGenStack(app, "HopperGenStack", {
  env: {
    account: process.env.CDK_DEFAULT_ACCOUNT,
    region: process.env.CDK_DEFAULT_REGION || "us-east-1",
  },
  description: "Fine-tuned SDXL model on Edward Hopper images. Runs on EKS",
});
