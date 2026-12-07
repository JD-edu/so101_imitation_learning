# 연습문제 — 101 GLFW 윈도우

## 목표
MuJoCo 렌더링의 토대가 되는 GLFW 윈도우/OpenGL 컨텍스트의 동작을 이해한다.

## 과제
1. 윈도우 크기를 1024x768로 바꾸고, 윈도우 제목에 본인 이름을 넣어 실행하세요.
2. ESC 키를 누르면 창이 닫히도록 `glfw.set_key_callback`을 등록하세요.
   (힌트: `key == glfw.KEY_ESCAPE and action == glfw.PRESS`일 때 `glfw.set_window_should_close(window, True)`)
3. 창 배경색이 바뀌는지 확인하려면 `glClearColor`가 필요합니다. 다음을 루프 안에 추가해 보세요:
   ```python
   from OpenGL.GL import glClearColor, glClear, GL_COLOR_BUFFER_BIT
   glClearColor(0.2, 0.4, 0.6, 1)
   glClear(GL_COLOR_BUFFER_BIT)
   ```
   (`pip install PyOpenGL` 필요)

## 검증
- ESC 입력 시 프로그램이 에러 없이 정상 종료된다.
- 배경색이 지정한 색으로 채워진다.

## 생각해볼 점
- `glfw.swap_buffers(window)`가 없으면 화면에 아무것도 안 보이는 이유는? (더블 버퍼링)
