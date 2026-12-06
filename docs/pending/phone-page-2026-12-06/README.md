# Phone page update (staged 2026-12-06, NOT live yet)

Screen-off listening switch for the phone page (uses `/stream.mp3`, already in the backend).
Not copied into `backend/churchtranslate/listener/static/` during the 2026-12-06 service: changing the live page
shows every listener a "page updated, refresh" bar mid-sermon.

Apply after the service:

    cp docs/pending/phone-page-2026-12-06/{index.html,listen.js,listen.css} backend/churchtranslate/listener/static/

then remove the skip on `test_phone_page_has_an_opt_in_screen_off_switch` (tests/unit/test_listener_stream.py),
run the tests, restart the app, and check on a real phone with the screen off.
