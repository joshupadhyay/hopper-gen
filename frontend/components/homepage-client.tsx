"use client";

import Link from "next/link";
import { FormEvent, useEffect, useMemo, useRef, useState } from "react";

import type { PublishedArtworkSummary } from "@/lib/types";

type Props = {
  artworks: PublishedArtworkSummary[];
};

type PollStatus =
  | { status: "idle" }
  | { status: "pending"; message: string }
  | { status: "complete"; imageUrl: string; width?: number; height?: number }
  | { status: "failed"; error: string };

const POLL_INTERVAL_MS = 2000;
const POLL_MAX_ATTEMPTS = 90;

export function HomepageClient({ artworks }: Props) {
  const [prompt, setPrompt] = useState("");
  const [poll, setPoll] = useState<PollStatus>({ status: "idle" });
  const pollTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (pollTimer.current) clearTimeout(pollTimer.current);
    };
  }, []);

  const buttonLabel = useMemo(() => {
    if (poll.status === "pending") return poll.message;
    if (poll.status === "complete") return "Generate another";
    return "Generate";
  }, [poll]);

  const isBusy = poll.status === "pending";

  function scheduleNextPoll(callId: string, attempt: number) {
    pollTimer.current = setTimeout(() => pollStatus(callId, attempt + 1), POLL_INTERVAL_MS);
  }

  async function pollStatus(callId: string, attempt: number) {
    if (attempt > POLL_MAX_ATTEMPTS) {
      setPoll({ status: "failed", error: "Generation timed out." });
      return;
    }

    try {
      const response = await fetch(`/api/generations/${callId}`, { cache: "no-store" });
      const data = (await response.json()) as
        | { status: "pending" }
        | { status: "complete"; imageUrl: string; width?: number; height?: number }
        | { status: "failed"; error?: string };

      if (data.status === "complete") {
        setPoll({
          status: "complete",
          imageUrl: data.imageUrl,
          width: data.width,
          height: data.height,
        });
        return;
      }

      if (data.status === "failed") {
        setPoll({ status: "failed", error: data.error ?? "Generation failed." });
        return;
      }

      const message =
        attempt < 3 ? "Warming up model" : attempt < 10 ? "Generating image" : "Rendering result";
      setPoll({ status: "pending", message });
      scheduleNextPoll(callId, attempt);
    } catch {
      setPoll({ status: "failed", error: "Unable to reach the studio service." });
    }
  }

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (pollTimer.current) clearTimeout(pollTimer.current);
    setPoll({ status: "pending", message: "Warming up model" });

    try {
      const runName = crypto.randomUUID();
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ prompt, runName }),
      });

      const data = (await response.json()) as
        | { callId: string; runName: string }
        | { error: string };

      if (!response.ok || !("callId" in data)) {
        const error = "error" in data ? data.error : "Unable to start generation.";
        setPoll({ status: "failed", error });
        return;
      }

      pollStatus(data.callId, 0);
    } catch {
      setPoll({ status: "failed", error: "Unable to reach the studio service." });
    }
  }

  return (
    <main className="home-shell">
      <section className="hero-panel">
        <p className="eyebrow">Hopper Studio</p>
        <h1>Quiet paintings from a single line of text.</h1>
        <p className="lede">
          Describe the scene. The studio handles the Hopper framing, light, and
          fixed composition settings behind the curtain.{" "}
          <a
            className="lede-link"
            href="https://www.joshupadhyay.xyz/blog/serving-a-fine-tuned-image-model"
            target="_blank"
            rel="noreferrer"
          >
            How it&rsquo;s built
          </a>
          .
        </p>

        <form className="prompt-form" onSubmit={onSubmit}>
          <label className="sr-only" htmlFor="prompt">
            Describe your artwork
          </label>
          <textarea
            id="prompt"
            name="prompt"
            placeholder="A diner at dawn with rain on the windows"
            value={prompt}
            onChange={(event) => setPrompt(event.target.value)}
            rows={5}
            maxLength={400}
          />
          <div className="prompt-actions">
            <button className="primary-button" type="submit" disabled={isBusy}>
              {buttonLabel}
            </button>
            <span className="hint">Prompt only. No visible settings in v1.</span>
          </div>
        </form>

        {poll.status === "failed" ? <p className="form-error">{poll.error}</p> : null}

        {poll.status === "complete" ? (
          <figure className="result-figure">
            <img
              className="result-image"
              src={poll.imageUrl}
              alt={prompt || "Generated artwork"}
            />
            <figcaption>
              {poll.width && poll.height ? `${poll.width} × ${poll.height}` : null}
            </figcaption>
          </figure>
        ) : null}
      </section>

      <section className="gallery-panel" aria-label="Published artworks">
        <div className="gallery-header">
          <p className="eyebrow">Published Works</p>
          <p className="gallery-copy">
            Recent pieces from the public gallery. Each opens into a framed
            detail view with a shareable permalink.
          </p>
        </div>

        <div className="gallery-field">
          <div className="gallery-track">
            {[...artworks, ...artworks].map((artwork, index) => (
              <Link
                key={`${artwork.slug}-${index}`}
                className="gallery-card"
                href={`/artwork/${artwork.slug}`}
              >
                <div
                  className="gallery-thumb"
                  style={{
                    backgroundImage: `url(/artwork/${artwork.slug}/image)`,
                  }}
                />
                <div className="gallery-meta">
                  <strong>{artwork.title}</strong>
                  <span>{artwork.attribution}</span>
                </div>
              </Link>
            ))}
          </div>
        </div>
      </section>
    </main>
  );
}
