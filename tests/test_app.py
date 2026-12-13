import copy
import os
import re
import sys
import tempfile
import unittest

os.environ.setdefault("FLASK_SECRET_KEY", "test-secret-key-for-unit-tests")

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import app as app_mod


class EduPredictTestCase(unittest.TestCase):
    def setUp(self):
        self.orig_db = copy.deepcopy(app_mod.DB)
        self.orig_db_file = app_mod.DB_FILE
        self.tmp_dir = tempfile.TemporaryDirectory()
        app_mod.DB_FILE = os.path.join(self.tmp_dir.name, "test_db.json")
        # Reset DB from fresh init_db so passwords & sample records are deterministic
        app_mod.DB = app_mod.init_db()
        app_mod.app.config["TESTING"] = True
        app_mod.app.config["WTF_CSRF_ENABLED"] = True
        self.client = app_mod.app.test_client()

    def tearDown(self):
        app_mod.DB = self.orig_db
        app_mod.DB_FILE = self.orig_db_file
        self.tmp_dir.cleanup()

    def _get_csrf(self, path="/login"):
        resp = self.client.get(path, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        m = re.search(r'<meta name="csrf-token" content="([^"]+)"', resp.get_data(as_text=True))
        self.assertIsNotNone(m, f"CSRF meta tag missing on {path}")
        return m.group(1)

    def _login(self, email, password):
        pre_token = self._get_csrf("/login")
        res = self.client.post(
            "/api/auth/login",
            json={"email": email, "password": password},
            headers={"X-CSRFToken": pre_token},
        )
        post_token = self._get_csrf("/") if res.status_code == 200 else pre_token
        return res, post_token

    def test_health_and_login_page(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["status"], "ok")
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_csrf_required_for_mutations(self):
        res = self.client.post("/api/auth/login", json={"email": "admin@edupredict.edu", "password": "admin123"})
        self.assertEqual(res.status_code, 400)
        self.assertIn("CSRF", res.get_json()["error"])

    def test_auth_and_logout_flow(self):
        res, token = self._login("admin@edupredict.edu", "wrong")
        self.assertEqual(res.status_code, 401)

        res, token = self._login("admin@edupredict.edu", "admin123")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["role"], "admin")

        out = self.client.post("/logout", data={"csrf_token": token}, follow_redirects=False)
        self.assertEqual(out.status_code, 302)
        self.assertEqual(self.client.get("/api/admin/stats").status_code, 401)

    def test_rbac_boundaries(self):
        self.assertEqual(self.client.get("/api/admin/stats").status_code, 401)
        self.assertEqual(self.client.get("/api/faculty/stats").status_code, 401)
        self.assertEqual(self.client.get("/api/student/profile").status_code, 401)

        self._login("aisha@student.edu", "student123")
        self.assertEqual(self.client.get("/api/admin/stats").status_code, 403)
        self.assertEqual(self.client.get("/api/faculty/marks").status_code, 403)
        self.assertEqual(self.client.get("/api/student/profile").status_code, 200)

        self._login("anitha@edupredict.edu", "faculty123")
        self.assertEqual(self.client.get("/api/admin/students").status_code, 403)
        self.assertEqual(self.client.get("/api/student/marks").status_code, 403)
        self.assertEqual(self.client.get("/api/faculty/stats").status_code, 200)

    def test_all_page_routes_render_for_roles(self):
        admin_routes = [
            "/admin/dashboard", "/admin/students", "/admin/attendance", "/admin/marks",
            "/admin/fees", "/admin/predict", "/admin/announcements", "/admin/reports",
            "/admin/timetable", "/admin/faculty",
        ]
        faculty_routes = [
            "/faculty/dashboard", "/faculty/attendance", "/faculty/marks", "/faculty/announcements",
        ]
        student_routes = [
            "/student/dashboard", "/student/attendance", "/student/marks", "/student/fees",
            "/student/profile", "/student/timetable", "/student/materials", "/student/quiz",
        ]

        self._login("admin@edupredict.edu", "admin123")
        for r in admin_routes:
            resp = self.client.get(r)
            self.assertEqual(resp.status_code, 200, f"Admin route failed: {r}")

        self._login("anitha@edupredict.edu", "faculty123")
        for r in faculty_routes:
            resp = self.client.get(r)
            self.assertEqual(resp.status_code, 200, f"Faculty route failed: {r}")

        self._login("aisha@student.edu", "student123")
        for r in student_routes:
            resp = self.client.get(r)
            self.assertEqual(resp.status_code, 200, f"Student route failed: {r}")

    def test_admin_stats_courses_csv_and_no_id_collision(self):
        _, token = self._login("admin@edupredict.edu", "admin123")
        stats = self.client.get("/api/admin/stats").get_json()
        self.assertIn("course_distribution", stats)
        self.assertIn("B.Tech CS", stats["course_distribution"])

        # Delete STU0001 then add a new student -> must NOT overwrite STU0005
        del_res = self.client.delete("/api/admin/students/STU0001", headers={"X-CSRFToken": token})
        self.assertEqual(del_res.status_code, 200)
        add_res = self.client.post(
            "/api/admin/students",
            json={"name": "New Learner", "roll_no": "CS2026999", "email": "new@student.edu", "course": "B.Tech CS", "semester": 2},
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(add_res.status_code, 200)
        new_id = add_res.get_json()["id"]
        self.assertEqual(new_id, "STU0006")
        self.assertIn("STU0005", app_mod.DB["students"])

        # Course CRUD
        c_add = self.client.post(
            "/api/admin/courses",
            json={"name": "B.Tech AI", "subjects": "Python, Deep Learning"},
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(c_add.status_code, 200)
        self.assertIn("B.Tech AI", c_add.get_json()["courses"])

        # Cannot delete non-empty course
        self.assertEqual(
            self.client.delete("/api/admin/courses/B.Tech%20CS", headers={"X-CSRFToken": token}).status_code, 400
        )
        # Can delete empty course
        self.assertEqual(
            self.client.delete("/api/admin/courses/B.Tech%20AI", headers={"X-CSRFToken": token}).status_code, 200
        )

        # CSV import
        imp = self.client.post(
            "/api/admin/students/import",
            json={"csv_text": "name,roll_no,email,course,semester\nKiran Rao,CS2026101,kiran@student.edu,B.Tech CS,3"},
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(imp.status_code, 200)
        self.assertEqual(imp.get_json()["added"], 1)

        # Audit logs recorded
        logs = self.client.get("/api/admin/audit-logs").get_json()
        self.assertTrue(len(logs) >= 4)

    def test_faculty_subject_authorization_insights_and_bulk_marks(self):
        _, token = self._login("anitha@edupredict.edu", "faculty123")
        # fac001 teaches Data Structures, Algorithms, ML (NOT DBMS, NOT ECE student STU0004)
        bad_sub = self.client.put(
            "/api/faculty/marks/STU0001",
            json={"subject": "DBMS", "insem1": 20},
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(bad_sub.status_code, 403)

        bad_stu = self.client.put(
            "/api/faculty/marks/STU0004",
            json={"subject": "Data Structures", "insem1": 20},
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(bad_stu.status_code, 403)

        # Out-of-range marks rejected
        bad_val = self.client.put(
            "/api/faculty/marks/STU0001",
            json={"subject": "Data Structures", "insem1": 30},
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(bad_val.status_code, 400)

        # Bulk marks for authorized students
        bulk = self.client.post(
            "/api/faculty/marks/bulk",
            json={
                "subject": "Data Structures",
                "entries": {
                    "STU0001": {"insem1": 22, "insem_lab": 20, "insem2": 21, "end_sem": 42, "end_lab": 22},
                    "STU0002": {"insem1": 18, "insem_lab": 19, "insem2": 14, "end_sem": 30, "end_lab": 18},
                },
            },
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(bulk.status_code, 200)
        self.assertEqual(bulk.get_json()["updated"], 2)

        insights = self.client.get("/api/faculty/insights").get_json()
        self.assertTrue(len(insights["subject_analytics"]) == 3)

        # Intervention note
        note = self.client.post(
            "/api/faculty/interventions",
            json={"sid": "STU0002", "subject": "Data Structures", "note": "Review recursion trees", "notify_student": True},
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(note.status_code, 200)

        # Unauthorized intervention for DBMS
        bad_note = self.client.post(
            "/api/faculty/interventions",
            json={"sid": "STU0002", "subject": "DBMS", "note": "Unauthorized"},
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(bad_note.status_code, 403)

    def test_student_prediction_study_profile_and_quiz(self):
        _, token = self._login("aisha@student.edu", "student123")
        sp = self.client.put(
            "/api/student/study-profile",
            json={"study_hours_per_day": 5.5, "sleep_hours": 7.5, "stress_level": 3, "motivation_score": 9},
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(sp.status_code, 200)
        self.assertEqual(sp.get_json()["profile"]["study_hours_per_day"], 5.5)

        perf = self.client.get("/api/student/performance").get_json()
        self.assertIn(perf["prediction"], ("Excellent", "Good", "Average", "Poor"))
        self.assertTrue(perf["is_profile_customized"])
        self.assertTrue(len(perf["stage_trend"]) == 5)
        self.assertTrue(len(perf["top_factors"]) > 0)

        q = self.client.get("/api/student/quiz/question?recommended=1").get_json()
        self.assertIn("question", q)
        self.assertNotEqual(q["subject"], "Mixed")

        ans = self.client.post(
            "/api/student/quiz/answer",
            json={"question": q["question"], "answer": 0, "subject": q["subject"]},
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(ans.status_code, 200)
        self.assertEqual(ans.get_json()["subject"], q["subject"])

        recs = self.client.get("/api/student/quiz/recommendations").get_json()
        self.assertTrue(len(recs["recommendations"]) > 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
