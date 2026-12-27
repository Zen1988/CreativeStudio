import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from studio import media,portrait_trial,sdxl,local_repair


class PortraitTrialTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.regions=[[10,10,86,90],[115,10,90,96],[220,8,86,94]]
        source=self.root/"source.png"
        Image.new("RGB",(320,128),"white").save(source)
        self.source=media.save_bytes(self.root,source.read_bytes(),".png","shot.png")
        self.refs=[dict(name=str(i),sha256="ref"+str(i),path=f"{i}.png",role="identity_photo") for i in range(3)]
        self.plans=[dict(kind="face",guide=ref,crop=[x,0,120],regions=[[x,y,w,h,12]],
                         strength=.50,prompt="At a stall.",negative="blur")
                    for ref,(x,y,w,h) in zip(self.refs,self.regions)]

    def test_only_checkpoint_varies(self):
        graphs=[]
        for tag in ("v10","v20"):
            g=portrait_trial.graph(tag,self.source,self.plans,818)
            self.assertEqual(g.pop("model")["inputs"]["ckpt_name"],sdxl.ASIAN_REALISM[tag])
            for i,ref in enumerate(self.refs):
                prefix=f"actor_{i}_"
                self.assertEqual(g[prefix+"portrait"]["inputs"]["image"],"studio_"+ref["sha256"]+".png")
                self.assertEqual(g[prefix+"face"]["inputs"]["model"],["model",0])
                self.assertEqual(g[prefix+"crop"]["inputs"]["image"],["source",0])
                self.assertEqual(g[prefix+"sample"]["inputs"]["seed"],818+i)
            self.assertEqual(g["actor_2_protect"]["inputs"]["destination"],["actor_1_protect",0])
            self.assertEqual(g["result"]["inputs"]["images"],["actor_2_protect",0])
            graphs.append(g)
        self.assertEqual(*graphs)
        with self.assertRaises(ValueError):
            portrait_trial.graph("v10",self.source,self.plans[:1]*2,818)
        with self.assertRaises(ValueError):
            local_repair.repair_model(dict(kind="eyes",model=sdxl.ASIAN_REALISM["v20"]))

    def test_blind_order(self):
        engine=Mock()
        engine.config=dict(image_quality=dict(model="review.gguf"))
        engine.survey_opening.return_value=dict(A_evidence="Compatible cheekbones.",B_evidence="Wider nose bridge.",
            A_likeness="same",B_likeness="similar",A_quality="natural",B_quality="natural",closer="A")
        faces={"v10":{"path":"a"},"v20":{"path":"b"}}
        result=portrait_trial.compare(engine,{},self.refs[0],faces,True)
        self.assertEqual(result["closer"],"v20")
        job,prompt,schema,images=engine.survey_opening.call_args.args
        self.assertEqual(images[1][1],faces["v20"])
        self.assertNotIn("v20",prompt+str([k for k,v in images]))
        engine.survey_opening.return_value={}
        with self.assertRaises(ValueError):
            portrait_trial.compare(engine,{},self.refs[0],faces)

    @staticmethod
    def pair(pick):
        return [dict(closer=pick,reviewer=str(i),order=order,
                     ratings={k:dict(likeness="same",quality="natural") for k in order})
                for i,order in enumerate([["v10","v20"],["v20","v10"]])]

    def test_likeness_ranking_cannot_hide_one_bad_actor(self):
        votes=[self.pair("v10"),self.pair("v20"),self.pair("v20")]
        result=portrait_trial.decide(self.refs,votes)
        self.assertEqual(result["choice"],"v20")
        votes[0][1]["ratings"]["v20"]["likeness"]="different"
        votes[1][0]["ratings"]["v10"]["quality"]="distorted"
        result=portrait_trial.decide(self.refs,votes)
        self.assertEqual(result["preferred"],"v20")
        self.assertIsNone(result["choice"])
        votes[2][1]["closer"]="v10"
        self.assertIsNone(portrait_trial.decide(self.refs,votes)["preferred"])
        votes[2][1]["reviewer"]="0"
        with self.assertRaises(ValueError):
            portrait_trial.decide(self.refs,votes)

    def test_preference_follows_only_a_convincing_portrait(self):
        votes=[self.pair("v10"),self.pair("v20"),self.pair("v20")]
        votes[0][1]["ratings"]["v20"]["likeness"]="different"
        votes[1][0]["ratings"]["v10"]["quality"]="distorted"
        votes[2][0]["ratings"]["v20"]["quality"]="unclear"
        trial=portrait_trial.decide(self.refs,votes)
        self.assertIsNone(trial["choice"])
        self.assertEqual(portrait_trial.recommendation(trial,self.refs[0]),"v10")
        self.assertEqual(portrait_trial.recommendation(trial,self.refs[1]),"v20")
        self.assertIsNone(portrait_trial.recommendation(trial,self.refs[2]))
        self.assertIsNone(portrait_trial.recommendation(trial,dict(sha256="replacement")))
