from feast import Entity
from feast.value_type import ValueType

# Stable entity key: one row of soil/weather readings belongs to a (synthetic) field.
field = Entity(
    name="field",
    join_keys=["field_id"],
    value_type=ValueType.STRING,
    description="A farm field / plot. Synthetic id in the course dataset.",
    tags={"owner": "ahmad"},
)
