import copy
import hashlib
import unittest
from studio import music_map,storyline


class MusicMapTests(unittest.TestCase):
    def mapping(self):
        lyrics = "第一句\n0:10.5\n第二句\n\n重複副歌\n\n重複副歌"
        lines = music_map.parse_lyrics(lyrics)
        for line,(start,end) in zip(lines,[(4,8),(10.5,14),(20,24),(30,34)]):
            line.update(start=start,end=end,words=[],review_flags=[])
        vocals = [{"start":4,"end":14},{"start":20,"end":24},{"start":30,"end":34}]
        return lyrics,{"approved":True,"lyrics_sha256":hashlib.sha256(lyrics.encode()).hexdigest(),
            "audio_sha256":"audio","lines":lines,"vocal_segments":vocals,
            "sections":music_map.sections_from_lines(lines,40,vocals)}

    def test_supplied_timestamp_is_not_treated_as_a_sung_line(self):
        lines = music_map.parse_lyrics("第一句\n0:59.5\n第二句\n[Chorus]\n副歌")
        self.assertEqual(len(lines),3)
        self.assertEqual(lines[1]["anchor"],59.5)
        windows = music_map.alignment_windows(lines,100)
        self.assertEqual(windows[0]["end"],59.5)
        self.assertEqual(windows[1]["start"],59.5)
        self.assertEqual(lines[2]["section_hint"],"Chorus")

    def test_forced_alignment_keeps_original_text_and_real_word_spans(self):
        original = music_map.parse_lyrics("第一句\n第二句")
        segments = [{"text":"第一句第二句","words":[{"word":"第一句","start":2,"end":4,"probability":.9},{"word":"第二句","start":6,"end":8,"probability":.8}]}]
        aligned = music_map.align_lines(original,segments,10)
        self.assertEqual(aligned[0]["text"],"第一句")
        self.assertEqual((aligned[0]["start"],aligned[0]["end"]),(12,14))
        self.assertEqual((aligned[1]["start"],aligned[1]["end"]),(16,18))
        segments[0]["words"][1]["word"] = "wrong lyric"
        with self.assertRaisesRegex(ValueError,"No evenly spaced fallback"):
            music_map.align_lines(original,segments)

    def test_repeated_lyrics_create_reviewable_chorus_candidates_and_instrumental_gaps(self):
        _,mapping = self.mapping()
        choruses = [s for s in mapping["sections"] if s["source"]=="repeated_lyric_block_candidate"]
        self.assertEqual(len(choruses),2)
        self.assertEqual(choruses[0]["start"],20)
        self.assertTrue(any(s["label"].startswith("Intro") and s["end"]==4 for s in mapping["sections"]))

    def test_shot_timeline_uses_lyric_boundaries_and_covers_the_song(self):
        lyrics,mapping = self.mapping()
        project = {"mode":"music","story":"Story","music":{"lyrics":lyrics,"lyrics_applicable":True,"alignment":mapping,
            "prepared":{"analysis":{"duration":40,"beat_times":list(range(40))}}}}
        rows = storyline.timeline(project)
        self.assertAlmostEqual(sum(row["duration"] for row in rows),40)
        self.assertTrue(all(1<=row["duration"]<=8 for row in rows))
        self.assertIn(10.5,[row["start"] for row in rows])
        self.assertTrue(any("第二句" in row["lyric_text"] and row["start"]>=10 for row in rows))
        self.assertGreater(len({row["duration"] for row in rows}),1)
        self.assertTrue(any(row["vocal_state"]=="instrumental_candidate" for row in rows))

    def test_old_storyline_cannot_claim_new_lyric_synchronization(self):
        lyrics,mapping = self.mapping()
        project = {"mode":"music","music":{"lyrics_applicable":True,"lyrics":lyrics,"alignment":mapping}}
        with self.assertRaisesRegex(ValueError,"predates"):
            music_map.require_approved(project,planned=True)
        project["storyline_music_map"] = music_map.signature(mapping)
        music_map.require_approved(project,planned=True)
        mapping["approved"] = False
        with self.assertRaisesRegex(ValueError,"review and approve"):
            music_map.require_approved(project)

    def test_invalid_timings_are_not_approvable(self):
        _,mapping = self.mapping()
        value = copy.deepcopy(mapping)
        value["lines"][0]["end"] = -1
        with self.assertRaisesRegex(ValueError,"Review timing"):
            music_map.validate(value,40)

    def test_supplied_cue_wins_over_a_nearby_section_end(self):
        lyrics,mapping=self.mapping()
        mapping["lines"][0].update(start=46.5,end=59.32)
        mapping["lines"][1].update(start=59.5,end=62,anchor=59.5)
        mapping["lines"]=mapping["lines"][:2]
        mapping["sections"]=[{"id":"s1","label":"Verse 1","start":46.5,"end":59.32},
                             {"id":"s2","label":"Verse 2","start":59.5,"end":62}]
        project={"mode":"music","music":{"alignment":mapping,"prepared":{"analysis":{"duration":80}}}}
        slots=music_map.timed_slots(project)
        self.assertIn(59.5,[slot["start"] for slot in slots])
        self.assertTrue(all(1<=slot["duration"]<=8 for slot in slots))

    def test_acoustic_anchors_skip_unrelated_intro_and_match_spoken_number_forms(self):
        lines=music_map.parse_lyrics("二〇〇〇年的八月\n夜色被尖叫撕裂")
        heard=[{"words":[{"word":"unrelated opening","start":1,"end":8},{"word":"2000年的8月","start":46,"end":49},
                            {"word":"夜色被尖叫撕裂","start":49.5,"end":53}]}]
        anchors=music_map.acoustic_anchors(lines,heard)
        self.assertEqual(anchors[lines[0]["id"]]["start"],46)
        self.assertEqual(anchors[lines[1]["id"]]["start"],49.5)
        self.assertGreater(anchors[lines[0]["id"]]["matched_fraction"],.8)

    def test_reviewing_timing_does_not_replace_the_existing_storyline(self):
        import tempfile
        from studio.store import Store
        from studio.service import Studio
        from tests.test_studio_production import FakeEngine
        lyrics,mapping = self.mapping()
        mapping["approved"] = False
        with tempfile.TemporaryDirectory() as root:
            store=Store(root)
            p=store.create("Song","Story","music",{"lyrics":lyrics,"lyrics_applicable":True,"input":{"sha256":"audio"},
                "prepared":{"analysis":{"duration":40}},"alignment":mapping})
            before=[{"id":"existing_plot","summary":"Keep this good story"}]
            store.update(p["id"],p["revision"],lambda value:value.update(storyline=copy.deepcopy(before)))
            studio=Studio(store,FakeEngine(root))
            p=store.get(p["id"])
            edits=[{"id":line["id"],"start":line["start"]+(1 if index==0 else 0),"end":line["end"]} for index,line in enumerate(mapping["lines"])]
            result=studio.command(p["id"],{"revision":p["revision"],"action":"approve_music_alignment","lines":edits})
            reviewed=result["project"]
            self.assertEqual(reviewed["storyline"],before)
            self.assertTrue(reviewed["music"]["alignment"]["approved"])
            self.assertEqual(reviewed["music"]["alignment"]["lines"][0]["text"],mapping["lines"][0]["text"])
            self.assertEqual(reviewed["music"]["alignment"]["lines"][0]["source"],"human_timing_edit")


if __name__=="__main__":
    unittest.main()
