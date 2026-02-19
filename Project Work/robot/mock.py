# robot/mock.py

class MockRobot:
    def connect(self):
        print("[MOCK] connect")

    def disconnect(self):
        print("[MOCK] disconnect")

    def movej(self, x, y, z, r=0, v=50, a=50):
        print(f"[MOCK] MovJ to (X={x:.1f}, Y={y:.1f}, Z={z:.1f}, R={r:.1f}, v={v}, a={a})")

    def suction_on(self):
        print("[MOCK] Suction ON")

    def suction_off(self):
        print("[MOCK] Suction OFF")
