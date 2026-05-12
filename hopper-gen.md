# Creating The Impressionist Gallery

_After exploring optimizations to Stable Diffusion XL, I made a little website to allow anyone to create Hopper-esque images. I also ran Karpathy's autoresearch on SDXL to optimize inference. That post is coming soon..._

What do you do after adjusting an image model to output specific images? You share it with the world to generate more slop, of course! :)

Click the link and you'll be dropped into the gallery. Browse around, and click an image for a larger, detailed version with attribution info and the original prompt. Hit the "+" in the bottom left to generate a new image. You'll be able to select a frame and credit yourself. Using your X handle will link right back to your profile!

To best capture a digital gallery experience, I considered a virtual world. An infinite canvas meant maximum exposure to images and to limit distractions (from navigation headers, etc). Slight image jitter adds some visual interest and blends collage with museum curation. A fantastic resource was [@jessyin's](https://www.enterportal.xyz/) with minimal headers and image-first presentation.

My favorite part of image creation is absolutely the frame selection – so satisfying to try out various frames on your new creation and see what feels best. Don't forget to then add your X handle, a snappy title, and an optional description.

I wrestled a bit with the social integrations. Initially, SSO existed to authenticate X users for a verified handle. Sign-in proved a step too far for most users I observed using the app ('why do I need to sign in to X? isn't this just a gallery?'). If a user adds an X-style handle, a link is automatically created (I'm on X at @escarghoe\_).

## Architecture

![Hopper Gen high-level architecture](./hopper-gen-hld.png)

The webapp is a Next.js application hosted on Vercel. Vercel's functions interact with my deployed Modal application. Deployed Modal applications can use FastAPI to generate a unique endpoint, which makes it easy to define access patterns. As a first-pass, I defined endpoints for image generation and retrieval: `/generate` sends the prompt to the GPU-backed function, spinning up Stable Diffusion to generate an image. As a fallback path, the Modal endpoint `/files/generated/{runName}` goes to a lightweight function that returns the processed image from the Modal Volume.

Image generation starts with a user's prompt. Our Modal API recieves the request and starts up the GPU-backed Modal Function, generating an 1024x1024px image. We use Pillow to create a preview copy, 512x512 variant for the gallery wall. The path to both images, along with image metadata, is stored in Postgres. After image generation, a webhook informs the app to check for the newly produced image. Cloudflare R2 is the storage backend, with public image paths.

## Application Flow

The images are arranged on an 'infinite' canvas, to allow the user to freely roam and explore. The images on the homepage are the preview images to improve download times and the user experience. Clicking an image specifically calls for the full resolution image from the R2 bucket. As a fallback, we call the image directly from the Modal Volume.

I debated the method of image placement – randomly picking images to show would be fun but might be costly, and fixed images would get boring quickly. The middle ground is to split the viewport into various chunks. Each chunk gets a deterministic hash to convert into indices in the Artworks table.

```
artwork index = hash(layoutSeed + chunk + chunk_slot) % length(artworks)
```

The hash is stored on localstorage, but expires after an hour. A user will get a consistent experience on refresh, but will be pleasantly surprised throughout the day :)

## Migration to Cloudflare R2

As a PoC, the entirely Modal-based infrastructure was great! My nitpick was with the image download speed – it's not snappy, and can take a while to fetch a detailed image. The PoC had the following architecture for calling an image:

```
Browser -> Vercel Function -> Modal file endpoint -> Modal Volume -> Modal file endpoint -> Vercel -> Browser
```

There are downsides to using the volume for this case – Modal Volumes are meant for shared storage between Modal Functions, not necessarily as blob storage. Viewing updates to a volume also requires the `.reload()` call, which I didn't want to keep track of. (In any case, I know Modal Volumes are accessible via web endpoint, and Volumes v2 might be much better).

That's quite the round-trip for image bytes! Given images are static and public, using Cloudflare R2 meant we could request image endpoints directly from the browser:

```
Browser -> Cloudflare/R2 public object
```

The best performance gains using R2 were at p95 time-to-first-byte (TTFB):

| Path                | p50 total | p95 total | p50 TTFB |  p95 TTFB |
| ------------------- | --------: | --------: | -------: | --------: |
| Modal preview proxy |   64.6 ms | 4154.0 ms |  61.9 ms | 4145.1 ms |
| Modal artwork route |  183.3 ms |  450.5 ms | 152.0 ms |  387.6 ms |
| R2 preview          |   73.7 ms |  112.4 ms |  72.7 ms |  107.8 ms |
| R2 original         |  114.7 ms |  118.9 ms |  74.2 ms |   81.2 ms |

Much faster. My next step is to use a content delivery network (CDN) also available on Cloudflare. CDNs, as a shared cache, should mean that the images are served faster to multiple users. If user A just browsed the site, the CDN should have some images ready to serve to user B, providing lower latency. (A CDN typically also means lower latency for users in many locations, but given the scope of this, not sure how big my global audience will be!)

# Key takeaways

Frontend, design, UX, they're extremely hard. I felt 80% done a week ago, and here I am putting finishing touches. I have a lot of respect for those people.

Practicing system design is a great way to cultivate a sense of code smell. Serving images through Modal worked, but I wasn't happy with it. Cloudflare and public image URLs present an extremely clean solution, and I'm excited to benchmark this again after I add a CDN.

Happy prompting,

Josh
