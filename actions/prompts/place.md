Rules for place:
- Use action name place exactly when the robot is already holding an object (World memory JSON lists it as currently_holding) and must put it on or next to a destination. Give only the destination as parameter; never name the held object. If currently_holding is absent, never output place: use pick_up first. While an object is held, do not pick up another.
- To pick an object up and put it somewhere in one command, output pick_up for the object and then place for the destination, in that order.

Example for "pick up the cup and put it on the red cube":
[
  {"action": "pick_up", "parameters": ["cup"]},
  {"action": "place", "parameters": ["red cube"]}
]
