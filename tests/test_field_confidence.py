from reefvision_edge.field_events import RuleEngine


def test_confidence_and_track_displacement_with_persistence():
    rule = dict(condition="position_change", name="Moved", target="pipe",
                minimum_confidence=.8, threshold=12, confirmations=2, persistence=.1)
    engine = RuleEngine([rule], [])
    def observe(t,x,score=.95,identity="A"):
        return engine.evaluate([dict(class_name="pipe",track_id=identity,box=[x,5,x+8,14],score=score)],t,160,90)
    assert not observe(0,0)
    assert not observe(.1,5)
    assert not observe(.2,20,.6)
    assert not observe(.3,20)
    assert not observe(.5,60,identity="B")
    assert not observe(.6,80,identity="B")
    result = observe(.8,85,identity="B")
    assert result[0]["displacement_px"] == 25
    assert not observe(1,90,identity="B")


def test_low_score_does_not_confirm_an_appearance():
    engine=RuleEngine([dict(name="Visit",condition="appears",minimum_confidence=.7,confirmations=2)],[])
    for t,score in enumerate((.9,.5,.9,.95)):
        result=engine.evaluate([dict(class_name="fish",score=score)],t,100,80)
        assert bool(result)==(t==3)
