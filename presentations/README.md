# Presentations

Every presentation is a folder here, and the page at
<https://debnsuma.github.io/my-blog/presentations/> lists them.

## Adding one

1. Make a folder with a short name, for example `presentations/my-new-talk/`.
2. Put the deck in it as `index.html`, with every file it needs next to it. A deck that is one
   self-contained HTML file needs nothing else.
3. Add `thumbnail.png`, a 960 x 540 picture of the first slide.
4. Add an entry to `presentations.yml`: title, path, image, date and a one-line description.
   Keep the description to what the talk is about: no event name and no slide count.
5. From the top of the repository, run `quarto render`, then commit and push.

The deck is then online at `https://debnsuma.github.io/my-blog/presentations/my-new-talk/`.

## Changing a picture later

Browsers keep a copy of each card picture. If you replace a `thumbnail.png`, also change its
entry in `presentations.yml` so the address is new, by adding or raising a version number:
`image: my-new-talk/thumbnail.png?v=2`. The file keeps its name. Without this, people who
visited before keep seeing the old picture.

## How it is wired

- `index.qmd` is the Presentations page. It builds its cards from `presentations.yml`.
- `_quarto.yml` at the top of the repository copies every folder under `presentations/` into
  `docs/` unchanged, and adds the Presentations tab to the navigation bar.
- Quarto does not touch the decks. Whatever is in a deck's folder is what gets published.
