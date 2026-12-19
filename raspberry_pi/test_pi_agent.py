"""Hardware-free tests for the WildGuard Raspberry Pi agent."""
import unittest
from unittest.mock import Mock, patch
import pi_agent


class PiAgentTests(unittest.TestCase):
    @patch("pi_agent.requests.post")
    def test_send_image_uses_multipart_and_pi_source(self, post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"status": "success", "prediction": "empty", "alert": False}
        post.return_value = response
        result = pi_agent.send_image(b"fake-jpeg", "http://localhost:5000/predict", 3)
        self.assertEqual(result["prediction"], "empty")
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs["headers"]["X-Camera-Source"], "Raspberry Pi")
        self.assertIn("image", kwargs["files"])
        self.assertEqual(kwargs["timeout"], 3)

    @patch.dict("os.environ", {"WILDGUARD_HARDWARE_CONFIRMED": "no"}, clear=False)
    def test_hardware_mode_is_locked_until_confirmed(self):
        self.assertEqual(pi_agent.run_hardware("http://localhost:5000/predict", 1, 1, 0.85, 0, 1, 0.7), 2)


if __name__ == "__main__":
    unittest.main()
