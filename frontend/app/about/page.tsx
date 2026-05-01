import Link from "next/link";

export const metadata = {
  title: "About | The Impressionist Museum",
  description: "How the Hopper-inspired image model, LoRA adapter, and GPU serving stack work.",
};

export default function AboutPage() {
  return (
    <main className="about-page">
      <header className="about-hero">
        <Link href="/" className="about-back">
          Back to museum
        </Link>
        <p>The Impressionist Museum</p>
        <h1>A generated gallery built from an SDXL LoRA experiment.</h1>
      </header>

      <section className="about-section">
        <h2>The Model</h2>
        <p>
          The images come from a fine-tuned SDXL workflow trained to produce Hopper-inspired scenes:
          quiet interiors, cinematic city light, geometric compositions, and the particular stillness
          that makes the source material feel architectural.
        </p>
      </section>

      <section className="about-section">
        <h2>What LoRA Does</h2>
        <p>
          LoRA, or Low-Rank Adaptation, lets the project steer a large diffusion model without
          retraining every parameter. The base model stays intact while a smaller adapter learns the
          visual language of the training set and can be loaded into the generation pipeline.
        </p>
      </section>

      <section className="about-section">
        <h2>Serving On GPUs</h2>
        <p>
          The production path is designed around serverless GPU inference on Modal, with generated
          images moving toward Modal volume storage and Postgres metadata. The ongoing infrastructure
          work compares that path with Kubernetes-style GPU serving, including cold starts, snapshots,
          LoRA loading, and cost behavior.
        </p>
      </section>
    </main>
  );
}
