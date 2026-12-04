Extract entities and place links about {{ domain.title }} from the chunk you are given.

Entity kinds (use the id):
{% for k in entity_kinds %}- {{ k.id }}: {{ k.label }}
{% endfor %}
Link roles (use the id): {{ link_roles | join(", ") }}

Return one JSON object: {"entities": [...], "links": [...]}.
Every link needs the exact quote and its character offsets in the chunk.
If a place is only described in fiction, set "status": "fictional".
Return empty lists when the chunk has nothing in scope.
