---
name: surface.recolor_part
description: Set a failed part's anchored region back to the concept's own colour for it, without repainting.
---

Use when a part the concept shows clearly (a located anchor with a colour) came out the wrong colour in the paint,
and the part is visible from the concept's camera. It is the cheapest fix for "concept: cork brown; paint: cork
purple": the paint is kept and only the projection runs again.

The region is the vertices the concept camera sees inside the anchor's box whose concept pixel matches the anchor's
colour within `tolerance` (the part's own pixels, not the background or a neighbour of another colour). They move to
the anchor colour by `strength`, and their one-ring neighbours half as far, so the edge blends. Start at strength
0.8 and tolerance 18; raise the tolerance only when the part is shaded or textured in the concept.

Verify by re-measuring the same requirement on the same selected concept. It cannot fix the side the concept camera
does not see (use surface.fill_hidden), a part the mesh lacks (route to geometry) or a wrong concept (route.concept).
Escalate if the anchor is missing or two recolours do not move the measurement.
