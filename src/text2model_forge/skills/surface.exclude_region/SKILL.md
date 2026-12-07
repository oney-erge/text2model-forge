---
name: surface.exclude_region
description: Keep the concept's colours out of a part's anchored region; the painted views colour it.
---

Use when the concept projects something onto the model that is not part of it: a shadow, a background scrap, a
prop drawn over the subject, or a part the mesh does not have, so its colour lands on the surface behind.

Vertices whose concept pixel lies in the target requirement's anchor box take their colour from the painted views
instead. Nothing else changes.

Verify the same requirement on the same selected concept. Escalate if the region holds a colour the brief needs from
the concept: excluding it would lose that colour; prefer surface.recolor_part.
