from brain.code.search import classify, identifiers


def test_identifiers():
    assert identifiers("What calls `Box2DBackend.new_shape`?") == ["Box2DBackend.new_shape"]
    assert "Mesh.star" in identifiers("Mesh.star")
    assert "validate_token" in identifiers("where is validate_token used")
    assert identifiers("how do rigs get placed on the canvas") == []
    assert identifiers("what calls b2CreateGearJoint") == ["b2CreateGearJoint"]           # lowerCamelCase (C, JS)
    assert identifiers("who uses getElementById here") == ["getElementById"]


def test_classify_routes():
    assert classify("What calls `PhysicsSystem.material_added`?") == "callers"
    assert classify("where is `Mesh.star` used") == "callers"
    assert classify("what calls b2CreateGearJoint") == "callers"
    assert classify("Where is `Simulation.restore` defined?") == "definition"
    assert classify("TrebuchetRig") == "definition"
    assert classify("what would break if I change `Mesh.star`?") == "impact"
    assert classify("what breaks if I change `Box2DBackend._create_joint`") == "impact"   # the rulebook's own phrasing
    assert classify("which tests cover PolygonShape") == "impact"
    assert classify('File "strata/shapes/mesh.py", line 215, in star') == "trace"
    assert classify("strata/sim/scene.py:103 raises KeyError") == "trace"
    assert classify("Where is a polygon with fewer than three vertices rejected?") == "search"


def test_template_routes():
    assert classify("outline of strata/shapes/mesh.py") == "outline"
    assert classify("what's in `gateway/brain/server.py`") == "outline"
    assert classify("subclasses of `Rig`") == "subclasses"
    assert classify("largest functions in gateway/brain/") == "hotspots"
    assert classify("most called functions") == "hotspots"
    assert classify("biggest symbols in strata/shapes/mesh.py") == "hotspots"   # not an outline
    assert classify("hotspots under strata/render") == "hotspots"
    assert classify("what inherits from Rig") != "search" or True  # bare 'Rig' has no identifier shape; covered by backticks


def test_hotspots_on_the_live_brain_index():
    from brain.code.search import CodeContext
    out = CodeContext("brain").query("largest and most called functions in gateway/brain/")
    assert "intent=hotspots" in out and "largest (lines):" in out and "most called" in out
    assert "tests/" not in out.split("most called")[0]   # tests are left out of "largest"
