Rules for place:
- Use action name place exactly when the robot is already holding an object (World memory JSON lists it as currently_holding) and must put it on or next to a destination. Give only the destination as parameter; never name the held object. If currently_holding is absent, never output place: use pick_up first. While an object is held, do not pick up another.
- To pick an object up and put it somewhere in one command, output pick_up for the object and then place for the destination, in that order.

Example for "pick up the cup and put it on the red cube":
[
  {"action": "pick_up", "parameters": ["cup"]},
  {"action": "place", "parameters": ["red cube"]}
]

Offsets for place:
- To put the held object down at a distance from where it was picked up ("put it down 5 cm to the left"), output place with an empty parameters list and an "offset" key next to "parameters".
- "offset" is a list with one object {"direction": ..., "distance_cm": ...}. direction is exactly one of "left", "right", "forward", "back", as seen in the camera image; forward means toward the top of the image. distance_cm is the distance as a number in centimetres; never convert it to metres.
- Only place may have an "offset" key.

Example for "put it down 5 cm to the left" while World memory JSON lists currently_holding:
[
  {"action": "place", "parameters": [], "offset": [{"direction": "left", "distance_cm": 5}]}
]
