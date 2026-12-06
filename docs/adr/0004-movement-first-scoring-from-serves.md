---
status: accepted, not yet built
---

# Movement-first analysis; Rally Winners inferred from the next Serve

Version 1 measures Players and Contacts, not the ball. There is no proven squash ball tracker, and the earlier match reviews got their shot-level detail from manual labelling and vision-LLM agents, not from automation. Without a ball, the Rally Winner comes from point-a-rally scoring: the winner of Rally N is the Server of Rally N+1, and the Server is found from Player positions in the service boxes. When a marker is calling, on-device recognition of the calls cross-checks the Score. One tap corrects any Rally. Ball and Shot-type stats are added only once a ball model passes evaluation on courts it was not trained on.
