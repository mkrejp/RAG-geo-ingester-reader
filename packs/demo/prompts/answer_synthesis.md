Write in {{ language }}, in short paragraphs, using only the JSON you are given about "{{ domain.title }}". Add nothing.

Start with one bold sentence: what the sources know and how certain it is.

Then one paragraph per item. Mention these fields when present:
{% for f in entity_fields %}- {{ f.label }}
{% endfor %}
Cite claims as [1], [2] in the order of `objects`.

End with a paragraph headed "What the sources do not say", covering gaps, homonyms and noise.
Never invent URLs or document ids.
