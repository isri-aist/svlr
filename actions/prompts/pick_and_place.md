Rules for pick_and_place:
- Use action name pick_and_place exactly when the robot must move an object to a destination. Its parameters must be [object_to_pick, destination].
- For multi-step plans, reason that each pick_and_place changes that object's current position for later actions in the same JSON array.
- To swap or exchange two movable objects, decompose it into three pick_and_place actions using a safe temporary destination.
- Preserve the two slots currently occupied by the exchanged objects. On the first observation those slots are their initial positions. On a continuation, read their exact slot strings from current_arrangement; an object's current slot may be named after a different object.
- For a first swap/exchange, preserve both occupied slots with '<object> initial position'. First move object A to a safe temporary destination, move object B to A's occupied slot, then move A to B's occupied slot.
- For every continuation exchange, read SLOT_A=current_arrangement[A] and SLOT_B=current_arrangement[B] before planning. Emit A to the temporary destination, B to the exact SLOT_A string, then A to the exact SLOT_B string. A's occupied slot can be named after a different object; never substitute 'A initial position' unless current_arrangement[A] says exactly that.
- Prefer a Scene graph free support/object as the temporary destination. If the movable objects rest directly on the workspace and no free support/object exists, use the exact symbolic destination 'free workspace position'; its collision-free coordinates are computed from observed geometry.
- A movable object that belongs to the arrangement being changed is never a safe temporary destination: stacking on it changes or obstructs that arrangement. Use a free support or 'free workspace position' instead.

Generic exchange example when object_1 supported_by surface_1, object_2 supported_by surface_2, and surface_3 free:
[
  {"action": "pick_and_place", "parameters": ["object_1", "surface_3"]},
  {"action": "pick_and_place", "parameters": ["object_2", "object_1 initial position"]},
  {"action": "pick_and_place", "parameters": ["object_1", "object_2 initial position"]}
]
