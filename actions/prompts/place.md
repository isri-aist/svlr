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
- To move an object that is not held by a distance ("move the cup 5 cm to the left"), output pick_up for the object and then place with an empty parameters list and an "offset", in that order. The distance is measured from where the object is now.
- To put the held object at a distance from another object ("put it 10 cm to the left of the bowl"), output place with that object as the only parameter and an "offset". The distance is measured from the centre of that object.
- "offset" is a list of objects {"direction": ..., "distance_cm": ...}; the distances add up. Use one object per direction the user names. direction is exactly one of "left", "right", "forward", "back", as seen in the camera image; forward means toward the top of the image. distance_cm is the distance as a positive number in centimetres; never convert it to metres.
- For a vague amount ("a bit", "a little", "slightly"), write "distance_cm": "default" instead of a number; never guess a number. The robot then moves its configured default distance.
- "A bit more", "a bit further" or "again" without a direction repeats the last offset. World memory JSON lists it as last_offset, with the object that was moved and its directions. Move that object again: output pick_up for it unless World memory JSON lists it as currently_holding, then place with an empty parameters list and the offset [{"direction": "same", "distance_cm": "default"}]. If the user gives a distance ("2 cm more"), write that number instead of "default". Write "same" even when last_offset is absent; the robot then asks the user for a direction.
- Only place may have an "offset" key.

Example for "put it down 5 cm to the left" while World memory JSON lists currently_holding:
[
  {"action": "place", "parameters": [], "offset": [{"direction": "left", "distance_cm": 5}]}
]

Example for "move the cup 5 cm to the left" while currently_holding is absent:
[
  {"action": "pick_up", "parameters": ["cup"]},
  {"action": "place", "parameters": [], "offset": [{"direction": "left", "distance_cm": 5}]}
]

Example for "put it 10 cm to the left of the bowl" while World memory JSON lists currently_holding:
[
  {"action": "place", "parameters": ["bowl"], "offset": [{"direction": "left", "distance_cm": 10}]}
]

Example for "put it down 3 cm to the left and 2 cm forward" while World memory JSON lists currently_holding:
[
  {"action": "place", "parameters": [], "offset": [{"direction": "left", "distance_cm": 3}, {"direction": "forward", "distance_cm": 2}]}
]

Example for "put it down a bit to the left" while World memory JSON lists currently_holding:
[
  {"action": "place", "parameters": [], "offset": [{"direction": "left", "distance_cm": "default"}]}
]

Example for "a bit more" while World memory JSON lists last_offset {"object": "cup", "directions": ["left"]} and currently_holding is absent:
[
  {"action": "pick_up", "parameters": ["cup"]},
  {"action": "place", "parameters": [], "offset": [{"direction": "same", "distance_cm": "default"}]}
]
