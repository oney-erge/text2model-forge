---
name: surface.fill_hidden
description: Colour the surface no camera saw from its mirror side or its seen neighbours.
---

Use when the failing colour is on surface no camera saw (the underside, the back of a symmetric object, a deep
gap), which the projection fills with the surface's mean colour.

`symmetry` copies the colour of the mirror vertex across the model's left-right centre: right for symmetric objects
and characters. `growth` spreads the colours of the seen neighbours inward, ring by ring: right for undersides and
gaps. The count of unseen vertices, and the coverage gate on it, do not change.

Verify by re-measuring the same requirement. It changes nothing the cameras saw. Escalate if the unseen surface is
large (the coverage gate fails) or the part needs a colour the model never saw: that needs new views, not a fill.
